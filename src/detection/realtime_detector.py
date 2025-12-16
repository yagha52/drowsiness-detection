"""
Real-time Drowsiness Detection (Tasks 2.1-2.3)

- Detect face + landmarks (MediaPipe)
- Extract EAR, MAR, head pose
- Run Random Forest model for alert/drowsy prediction
Press 'q' to quit, 's' to toggle landmark overlay.
"""

import cv2
import sys
import os
import joblib
import numpy as np
from collections import deque
import winsound

# Add parent directory to path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.face_detector import FaceDetector
from features.eye_aspect_ratio import calculate_avg_ear
from features.mouth_aspect_ratio import calculate_mar
from features.head_pose import HeadPoseEstimator


def load_model():
    """Load the trained Random Forest model once."""
    # Model lives at project_root/models/random_forest/rf_model.pkl
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
    model_path = os.path.join(project_root, "models", "random_forest", "rf_model.pkl")
    try:
        return joblib.load(model_path)
    except Exception as exc:
        print(f"❌ ERROR: Could not load model at {model_path}: {exc}")
        return None


def main():
    """Run real-time detection, feature extraction, and prediction."""

    print("=" * 60)
    print("REAL-TIME DROWSINESS DETECTION")
    print("=" * 60)
    print("Initializing MediaPipe Face Mesh...")

    # Initialize face detector and model
    detector = FaceDetector()
    model = load_model()
    if model is None:
        return False

    print("✅ Face detector initialized!")
    print("✅ Model loaded!")
    print("\nOpening webcam...")

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ ERROR: Cannot access webcam!")
        return False

    print("✅ Webcam opened successfully!")

    # Get webcam properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    print(f"\nWebcam: {width}x{height} @ {fps} FPS")
    print("\n" + "=" * 60)
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to show/hide landmarks")
    print("=" * 60)

    frame_count = 0
    show_landmarks = True
    faces_detected = 0
    # Tuning knobs for false positives
    min_drowsy_conf = 0.75           # raise if too many false drowsy
    smooth_window = 15               # number of recent frames to smooth over
    smooth_ratio = 0.7               # fraction of window that must be drowsy
    heuristic_ear_ok = 0.28          # if EAR above this and MAR below guard, bias to ALERT
    heuristic_mar_guard = 0.50
    recent_preds = deque(maxlen=smooth_window)
    drowsy_frames = deque(maxlen=10)  # for alerting
    last_beep_frame = -999
    pose_estimator = HeadPoseEstimator(width, height)

    try:
        while True:
            # Read frame
            ret, frame = cap.read()

            if not ret:
                print("\n❌ ERROR: Failed to read frame")
                break

            frame_count += 1

            # Detect face and get landmarks
            results = detector.detect_face(frame)
            landmarks = detector.get_landmarks(results, frame.shape[:2])

            # Default overlay frame
            annotated_frame = frame.copy()
            status_text = "No Face"
            status_color = (0, 0, 255)
            prob_text = ""

            if landmarks is not None:
                faces_detected += 1

                # Feature extraction
                left_eye, right_eye = detector.get_eye_landmarks(landmarks)
                mouth = detector.get_mouth_landmarks(landmarks)
                ear = calculate_avg_ear(left_eye, right_eye)
                mar = calculate_mar(mouth)
                pitch, yaw, roll = pose_estimator.get_pose(landmarks)

                # Prediction
                features = np.array([[ear, mar, pitch, yaw, roll]], dtype=np.float32)
                try:
                    pred = model.predict(features)[0]
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(features)[0]
                        pred_prob = float(proba[int(pred)])
                        drowsy_conf = float(proba[1])
                    else:
                        pred_prob = 0.0
                        drowsy_conf = 0.0
                except Exception as exc:  # safeguard against model runtime issues
                    print(f"Prediction error: {exc}")
                    pred = 0
                    pred_prob = 0.0
                    drowsy_conf = 0.0

                # Confidence gating + smoothing
                is_drowsy_frame = int(pred == 1 and drowsy_conf >= min_drowsy_conf)
                recent_preds.append(is_drowsy_frame)
                smoothed = int(sum(recent_preds) >= max(1, len(recent_preds) * smooth_ratio))

                # Heuristic guardrail: if eyes look open and mouth closed, force ALERT
                if ear >= heuristic_ear_ok and mar <= heuristic_mar_guard:
                    smoothed = 0

                status_text = "DROWSY" if smoothed == 1 else "ALERT"
                status_color = (0, 0, 255) if smoothed == 1 else (0, 255, 0)
                prob_text = f"{pred_prob:.2f} (P1={drowsy_conf:.2f})"

                # Draw landmarks if enabled
                if show_landmarks and results.multi_face_landmarks:
                    annotated_frame = detector.draw_landmarks(annotated_frame, results)

                # Overlay feature values
                cv2.putText(annotated_frame, f"EAR: {ear:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"MAR: {mar:.2f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Pitch: {pitch:.1f}", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Yaw: {yaw:.1f}", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Roll: {roll:.1f}", (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Alert buffering and audio/visual cues
            drowsy_frames.append(smoothed)
            if sum(drowsy_frames) >= 7:
                # Visual alert
                cv2.rectangle(annotated_frame, (0, 0), (width, height), (0, 0, 255), 10)
                cv2.putText(annotated_frame, "WAKE UP!", (width // 4, height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)

                # Beep every 30 frames while drowsy buffer is high
                if frame_count - last_beep_frame >= 30:
                    try:
                        winsound.Beep(1000, 500)  # 1000 Hz for 500 ms
                        last_beep_frame = frame_count
                    except Exception:
                        pass

            # Status + probability
            cv2.putText(annotated_frame, f"Status: {status_text}", (10, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
            if prob_text:
                cv2.putText(annotated_frame, f"Confidence: {prob_text}", (10, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            # Detection stats
            cv2.putText(
                annotated_frame,
                f'Frame: {frame_count}',
                (10, 260),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            if frame_count > 0:
                detection_rate = (faces_detected / frame_count) * 100
                cv2.putText(
                    annotated_frame,
                    f'Detection Rate: {detection_rate:.1f}%',
                    (10, 290),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            # Controls hint
            cv2.putText(
                annotated_frame,
                "Press 'q' to quit, 's' to toggle landmarks",
                (10, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

            # Display frame
            cv2.imshow('Real-time Drowsiness Detection', annotated_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print(f"\n✅ Session ended by user.")
                print(f"Total frames: {frame_count}")
                print(f"Faces detected: {faces_detected}")
                print(f"Detection rate: {(faces_detected/frame_count)*100:.1f}%")
                break
            elif key == ord('s'):
                show_landmarks = not show_landmarks
                status = "ON" if show_landmarks else "OFF"
                print(f"Landmarks: {status}")

    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")

    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\nWebcam released and windows closed.")

    return True


if __name__ == "__main__":
    print("\n")
    success = main()

    if success:
        print("\n" + "=" * 60)
        print("✅ REAL-TIME DROWSINESS DETECTION READY")
        print("=" * 60)
        print("Next: Task 2.4 (Alerts)")
        sys.exit(0)
    else:
        print("\n" + "=" * 60)
        print("❌ REAL-TIME DROWSINESS DETECTION FAILED")
        print("=" * 60)
        sys.exit(1)
