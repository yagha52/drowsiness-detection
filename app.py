"""
Streamlit web demo for the drowsiness detector.

Reuses the existing feature-extraction pipeline (MediaPipe FaceLandmarker,
EAR/MAR, head pose) and the trained Random Forest model, but swaps the
OpenCV desktop window + local webcam capture for a browser-based webcam
stream via streamlit-webrtc (real WebRTC, not HTTP frame-polling) so it can
run on a cloud host instead of a local machine.

NOTE on threading: streamlit-webrtc runs video_processor.recv() on a
separate WebRTC thread, not the main Streamlit script thread. All
per-session state (smoothing buffers, beep timing) therefore lives as
instance attributes on DrowsinessProcessor, not module-level globals —
streamlit-webrtc creates one processor instance per client session, so this
is naturally per-user without extra locking for the simple attribute
reads/writes used here.
"""

import os
import sys
import time
from collections import deque

import av
import cv2
import joblib
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from features.face_detector import FaceDetector
from features.eye_aspect_ratio import calculate_avg_ear
from features.mouth_aspect_ratio import calculate_mar
from features.head_pose import HeadPoseEstimator

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "random_forest", "rf_model.pkl")
BEEP_PATH = os.path.join(os.path.dirname(__file__), "assets", "beep.wav")

MIN_DROWSY_CONF = 0.75
SMOOTH_WINDOW = 15
SMOOTH_RATIO = 0.7
HEURISTIC_EAR_OK = 0.28
HEURISTIC_MAR_GUARD = 0.50
ALERT_FRAMES_THRESHOLD = 7
ALERT_BUFFER = 10

_detector = FaceDetector()
_model = joblib.load(MODEL_PATH)


class DrowsinessProcessor(VideoProcessorBase):
    def __init__(self):
        self.recent_preds = deque(maxlen=SMOOTH_WINDOW)
        self.drowsy_frames = deque(maxlen=ALERT_BUFFER)
        # Read by the main Streamlit thread (polled via st.fragment) to
        # decide whether to render the looping audio-alert widget.
        self.is_drowsy = False

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # Flip horizontally for a natural "mirror" view (like any video-call
        # app) — the raw camera frame reads backwards otherwise. Flip first
        # so detection and all drawn overlays land in the right place on
        # the already-mirrored image.
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        height, width = img.shape[:2]
        pose_estimator = HeadPoseEstimator(width, height)

        results = _detector.detect_face(img)
        landmarks = _detector.get_landmarks(results, img.shape[:2])

        annotated = img.copy()
        smoothed = 0

        if landmarks is not None:
            left_eye, right_eye = _detector.get_eye_landmarks(landmarks)
            mouth = _detector.get_mouth_landmarks(landmarks)
            ear = calculate_avg_ear(left_eye, right_eye)
            mar = calculate_mar(mouth)
            pitch, yaw, roll = pose_estimator.get_pose(landmarks)

            features = np.array([[ear, mar, pitch, yaw, roll]], dtype=np.float32)
            pred = _model.predict(features)[0]
            if hasattr(_model, "predict_proba"):
                proba = _model.predict_proba(features)[0]
                pred_prob = float(proba[int(pred)])
                drowsy_conf = float(proba[1])
            else:
                pred_prob = 0.0
                drowsy_conf = 0.0

            is_drowsy_frame = int(pred == 1 and drowsy_conf >= MIN_DROWSY_CONF)
            self.recent_preds.append(is_drowsy_frame)
            smoothed = int(sum(self.recent_preds) >= max(1, len(self.recent_preds) * SMOOTH_RATIO))

            if ear >= HEURISTIC_EAR_OK and mar <= HEURISTIC_MAR_GUARD:
                smoothed = 0

            annotated = _detector.draw_landmarks(annotated, results)

            status = "DROWSY" if smoothed == 1 else "ALERT"
            color = (0, 0, 255) if smoothed == 1 else (0, 255, 0)

            cv2.putText(annotated, f"EAR: {ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated, f"MAR: {mar:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated, f"Status: {status} ({pred_prob:.2f})", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        else:
            cv2.putText(annotated, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

        self.drowsy_frames.append(smoothed)
        if sum(self.drowsy_frames) >= ALERT_FRAMES_THRESHOLD:
            cv2.rectangle(annotated, (0, 0), (width, height), (0, 0, 255), 10)
            cv2.putText(annotated, "WAKE UP!", (width // 4, height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            self.is_drowsy = True
        else:
            self.is_drowsy = False

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


st.set_page_config(page_title="Driver Drowsiness Detection", page_icon="😴")
st.title("😴 Driver Drowsiness Detection")
st.write(
    "Real-time webcam demo. Detects eye closure (EAR), yawning (MAR), and head pose via "
    "MediaPipe FaceLandmarker, then classifies drowsy vs. alert with a trained Random Forest model. "
    "Allow webcam access and give it a few seconds to lock onto your face."
)

ctx = webrtc_streamer(
    key="drowsiness-detection",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=DrowsinessProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

# The video processor's recv() runs continuously on its own WebRTC thread.
# A manual `while True: ... time.sleep()` in the main script fights
# Streamlit's execution model (all st.audio calls land in the same script
# run, and Streamlit auto-generates element IDs from type+args, so even
# varied audio content collided — the auto-ID isn't a content hash).
# st.fragment(run_every=...) is the idiomatic tool for this: each tick is
# its own independent script run with its own element-ID namespace.
#
# loop=True instead of re-triggering a fresh autoplay every tick: browsers
# throttle/block *repeated* programmatic autoplay as a spam heuristic, even
# when each call is a genuinely distinct element — one continuously-looping
# element sidesteps that entirely. The fragment still polls every couple of
# seconds so the alarm stops promptly once no longer drowsy.
@st.fragment(run_every=2)
def _alert_check():
    if ctx.video_processor and ctx.video_processor.is_drowsy:
        st.audio(BEEP_PATH, autoplay=True, loop=True)


if ctx.state.playing:
    _alert_check()
