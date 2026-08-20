"""
Gradio web demo for the drowsiness detector.

Reuses the existing feature-extraction pipeline (MediaPipe face mesh, EAR/MAR,
head pose) and the trained Random Forest model, but swaps the OpenCV
desktop window + local webcam capture for a browser-based webcam stream so
it can run on Hugging Face Spaces instead of a local machine.
"""

import os
import sys

import cv2
import gradio as gr
import joblib
import numpy as np
import spaces
from collections import deque
from scipy.io import wavfile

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
BEEP_REPEAT_FRAMES = 20  # re-trigger the audio alert roughly every N frames while drowsy

detector = FaceDetector()
model = joblib.load(MODEL_PATH)
BEEP_SAMPLE_RATE, _BEEP_SAMPLES = wavfile.read(BEEP_PATH)


@spaces.GPU
def _zerogpu_startup_check():
    # Satisfies HF Spaces' ZeroGPU requirement that at least one function be
    # GPU-decorated, or the Space refuses to serve ("No @spaces.GPU function
    # detected during startup"). Everything here (mediapipe, scikit-learn) is
    # CPU-only, so this is never on the actual per-frame processing path —
    # routing every webcam frame through a GPU-allocation round trip would
    # make the live stream noticeably janky for no benefit.
    return True


_zerogpu_startup_check()


def process_frame(rgb_frame, recent_preds, drowsy_frames, frame_count, last_beep_frame):
    if rgb_frame is None:
        return None, "Waiting for webcam...", None, recent_preds, drowsy_frames, frame_count, last_beep_frame

    if recent_preds is None:
        recent_preds = deque(maxlen=SMOOTH_WINDOW)
    if drowsy_frames is None:
        drowsy_frames = deque(maxlen=ALERT_BUFFER)
    if frame_count is None:
        frame_count = 0
    if last_beep_frame is None:
        last_beep_frame = -999

    frame_count += 1
    beep_audio = None

    frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    height, width = frame.shape[:2]
    pose_estimator = HeadPoseEstimator(width, height)

    results = detector.detect_face(frame)
    landmarks = detector.get_landmarks(results, frame.shape[:2])

    annotated = frame.copy()
    status_text = "No face detected"
    smoothed = 0

    if landmarks is not None:
        left_eye, right_eye = detector.get_eye_landmarks(landmarks)
        mouth = detector.get_mouth_landmarks(landmarks)
        ear = calculate_avg_ear(left_eye, right_eye)
        mar = calculate_mar(mouth)
        pitch, yaw, roll = pose_estimator.get_pose(landmarks)

        features = np.array([[ear, mar, pitch, yaw, roll]], dtype=np.float32)
        pred = model.predict(features)[0]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            pred_prob = float(proba[int(pred)])
            drowsy_conf = float(proba[1])
        else:
            pred_prob = 0.0
            drowsy_conf = 0.0

        is_drowsy_frame = int(pred == 1 and drowsy_conf >= MIN_DROWSY_CONF)
        recent_preds.append(is_drowsy_frame)
        smoothed = int(sum(recent_preds) >= max(1, len(recent_preds) * SMOOTH_RATIO))

        if ear >= HEURISTIC_EAR_OK and mar <= HEURISTIC_MAR_GUARD:
            smoothed = 0

        annotated = detector.draw_landmarks(annotated, results)

        status = "DROWSY" if smoothed == 1 else "ALERT"
        color = (0, 0, 255) if smoothed == 1 else (0, 255, 0)
        status_text = f"{status} — EAR {ear:.2f} | MAR {mar:.2f} | conf {pred_prob:.2f}"

        cv2.putText(annotated, f"EAR: {ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"MAR: {mar:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Status: {status}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    drowsy_frames.append(smoothed)
    if sum(drowsy_frames) >= ALERT_FRAMES_THRESHOLD:
        cv2.rectangle(annotated, (0, 0), (width, height), (0, 0, 255), 10)
        cv2.putText(annotated, "WAKE UP!", (width // 4, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        status_text = "⚠️ DROWSY — WAKE UP! " + status_text

        if frame_count - last_beep_frame >= BEEP_REPEAT_FRAMES:
            # Gradio's Audio component only re-triggers autoplay when the
            # output *value* actually changes — returning the same static
            # file path every time meant it only ever played once. Returning
            # fresh (sample_rate, samples) data each trigger, with a tiny
            # inaudible last-sample tweak keyed on frame_count, guarantees
            # Gradio always sees a genuinely new value and replays the beep.
            samples = _BEEP_SAMPLES.copy()
            samples[-1] = np.int16(int(samples[-1]) ^ (frame_count % 4))
            beep_audio = (BEEP_SAMPLE_RATE, samples)
            last_beep_frame = frame_count

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return annotated_rgb, status_text, beep_audio, recent_preds, drowsy_frames, frame_count, last_beep_frame


with gr.Blocks(title="Driver Drowsiness Detection") as demo:
    gr.Markdown("# 😴 Driver Drowsiness Detection")
    gr.Markdown(
        "Real-time webcam demo. Detects eye closure (EAR), yawning (MAR), and head pose via "
        "MediaPipe Face Mesh, then classifies drowsy vs. alert with a trained Random Forest model. "
        "Allow webcam access and give it a few seconds to lock onto your face."
    )

    recent_preds_state = gr.State(None)
    drowsy_frames_state = gr.State(None)
    frame_count_state = gr.State(None)
    last_beep_frame_state = gr.State(None)

    with gr.Row():
        webcam = gr.Image(sources=["webcam"], streaming=True, label="Webcam")
        output_frame = gr.Image(label="Annotated Feed")

    status = gr.Textbox(label="Status", interactive=False)
    alert_audio = gr.Audio(label="Wake-up alert", autoplay=True)

    webcam.stream(
        fn=process_frame,
        inputs=[webcam, recent_preds_state, drowsy_frames_state, frame_count_state, last_beep_frame_state],
        outputs=[output_frame, status, alert_audio, recent_preds_state, drowsy_frames_state,
                 frame_count_state, last_beep_frame_state],
        stream_every=0.2,
        time_limit=None,
    )

if __name__ == "__main__":
    # ssr_mode=False: avoids Gradio's Node.js SSR subprocess, which was
    # unstable in this container (observed as the app starting then the
    # Node server silently stopping right after).
    demo.launch(server_name="0.0.0.0", ssr_mode=False)
