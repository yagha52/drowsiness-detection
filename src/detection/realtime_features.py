"""
Real-time Feature Extraction
Task 2.2 from Solo Roadmap

This script extends the face detector to calculate and display
drowsiness features (EAR, MAR) in real-time.
"""

import cv2
import sys
import os
import numpy as np

from utils.config import EAR_THRESHOLD, MAR_THRESHOLD

# Add parent directory to path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.face_detector import FaceDetector
from features.eye_aspect_ratio import calculate_avg_ear
from features.mouth_aspect_ratio import calculate_mar


def main():
    """Run real-time feature extraction."""
    
    print("=" * 60)
    print("REAL-TIME FEATURE EXTRACTION")
    print("=" * 60)
    print("Initializing features...")
    
    # Initialize face detector
    detector = FaceDetector()
    
    print("✅ Face detector initialized!")
    print("\nOpening webcam...")
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ ERROR: Cannot access webcam!")
        return False
    
    # Get webcam properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"✅ Webcam opened: {width}x{height}")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("=" * 60)
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("\n❌ ERROR: Failed to read frame")
                break
            
            frame_count += 1
            
            # Detect face
            results = detector.detect_face(frame)
            
            # Get 2D landmarks for EAR/MAR
            landmarks = detector.get_landmarks(results, (height, width))
            
            if landmarks is not None:
                # --- EAR Calculation ---
                left_eye, right_eye = detector.get_eye_landmarks(landmarks)
                # Calculate EAR for both eyes and average
                # calculate_avg_ear internally handles the individual calculations
                try:
                    ear = calculate_avg_ear(left_eye, right_eye)
                    
                    # Color code EAR (Green=Good, Red=Drowsy)
                    # Using standard threshold approx 0.25 for visualization
                    ear_color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)
                    
                    cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_color, 2)
                except Exception as e:
                    print(f"EAR Error: {e}")

                # --- MAR Calculation ---
                try:
                    mouth = detector.get_mouth_landmarks(landmarks)
                    mar = calculate_mar(mouth)
                    
                    # Color code MAR (Green=Good, Red=Yawning)
                    # Using standard threshold approx 0.75 for visualization
                    mar_color = (0, 255, 0) if mar < MAR_THRESHOLD else (0, 0, 255)
                    
                    cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, mar_color, 2)
                except Exception as e:
                    print(f"MAR Error: {e}")

                # Draw face mesh for visual feedback
                detector.draw_landmarks(frame, results)

            # Display frame
            cv2.imshow('Real-time Features', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n✅ Stopping...")
                break
                
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released.")
        
    return True

if __name__ == "__main__":
    main()
