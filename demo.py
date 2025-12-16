"""
Simple Demo Script
==================
Quick way to test the drowsiness detection system without full setup.

Usage:
    python demo.py                  # Use webcam
    python demo.py path/to/image.jpg  # Test on image
"""

import sys
import cv2
import numpy as np
import joblib
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from features.face_detector import FaceDetector
from features.eye_aspect_ratio import calculate_avg_ear
from features.mouth_aspect_ratio import calculate_mar


def load_model():
    """Load the trained model."""
    model_path = Path(__file__).parent / "models" / "random_forest" / "rf_model_optimized.pkl"
    if not model_path.exists():
        print(f"❌ Model not found at: {model_path}")
        print("Please ensure the model file exists.")
        return None
    return joblib.load(model_path)


def process_image(image_path):
    """Process a single image and display results."""
    print(f"\n{'='*60}")
    print("DROWSINESS DETECTION DEMO - IMAGE MODE")
    print(f"{'='*60}\n")

    # Load model and detector
    model = load_model()
    if model is None:
        return

    detector = FaceDetector()

    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"❌ Could not read image: {image_path}")
        return

    print(f"✅ Image loaded: {image.shape[1]}x{image.shape[0]}")

    # Detect face
    results = detector.detect_face(image)
    landmarks = detector.get_landmarks(results, image.shape[:2])

    if landmarks is None:
        print("❌ No face detected in image")
        detector.close()
        return

    print("✅ Face detected!")

    # Extract features
    left_eye, right_eye = detector.get_eye_landmarks(landmarks)
    mouth = detector.get_mouth_landmarks(landmarks)
    ear = calculate_avg_ear(left_eye, right_eye)
    mar = calculate_mar(mouth)

    print(f"\n📊 Features Extracted:")
    print(f"   EAR (Eye Aspect Ratio): {ear:.4f}")
    print(f"   MAR (Mouth Aspect Ratio): {mar:.4f}")

    # Predict
    features = np.array([[ear, mar]], dtype=np.float32)
    prediction = model.predict(features)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        confidence = float(proba[int(prediction)]) * 100
    else:
        confidence = 0.0

    status = "DROWSY" if prediction == 1 else "ALERT"
    status_color = (0, 0, 255) if prediction == 1 else (0, 255, 0)

    print(f"\n🎯 Prediction: {status} (Confidence: {confidence:.1f}%)")

    # Draw results on image
    annotated = image.copy()

    # Draw landmarks
    if results.multi_face_landmarks:
        annotated = detector.draw_landmarks(annotated, results)

    # Add text
    cv2.putText(annotated, f"EAR: {ear:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated, f"MAR: {mar:.2f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated, f"Status: {status}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)
    cv2.putText(annotated, f"Confidence: {confidence:.1f}%", (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    # Display
    cv2.imshow('Drowsiness Detection Demo', annotated)
    print(f"\nPress any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    detector.close()
    print(f"\n{'='*60}")
    print("Demo complete!")
    print(f"{'='*60}\n")


def process_webcam():
    """Run real-time detection on webcam."""
    print(f"\n{'='*60}")
    print("DROWSINESS DETECTION DEMO - WEBCAM MODE")
    print(f"{'='*60}\n")
    print("Starting real-time detection...")
    print("Press 'q' to quit\n")

    # Import and run the full detector
    from detection.realtime_detector import main
    main()


def main():
    """Main entry point."""
    print("\n" + "="*60)
    print("🚗 DROWSINESS DETECTION SYSTEM - DEMO")
    print("="*60)

    # Check arguments
    if len(sys.argv) > 1:
        # Image mode
        image_path = Path(sys.argv[1])
        if not image_path.exists():
            print(f"\n❌ File not found: {image_path}")
            print("\nUsage:")
            print("  python demo.py                  # Use webcam")
            print("  python demo.py path/to/image.jpg  # Test on image")
            return
        process_image(image_path)
    else:
        # Webcam mode
        process_webcam()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
