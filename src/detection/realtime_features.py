"""
Real-time Feature Extraction
Task 2.2 from Solo Roadmap

This script extends the face detector to calculate and display
drowsiness features (EAR, MAR, Head Pose) in real-time.
"""

import cv2
import sys
import os
import numpy as np

# Add parent directory to path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.face_detector import FaceDetector
from features.eye_aspect_ratio import calculate_avg_ear
from features.mouth_aspect_ratio import calculate_mar
from features.head_pose import HeadPoseEstimator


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
    
    # Initialize head pose estimator
    pose_estimator = HeadPoseEstimator(width, height)
    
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
                    ear_color = (0, 255, 0) if ear > 0.25 else (0, 0, 255)
                    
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
                    mar_color = (0, 255, 0) if mar < 0.75 else (0, 0, 255)
                    
                    cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, mar_color, 2)
                except Exception as e:
                    print(f"MAR Error: {e}")

                # --- Head Pose ---
                try:
                    # For head pose, we typically need 3D landmarks or key points
                    # The current HeadPoseEstimator.get_pose expects specific format
                    # Let's check what it expects.
                    # Looking at source code it takes landmarks_3d from detector
                    
                    # We need 3D landmarks for head pose
                    # FaceDetector computes them but get_landmarks returns 2D or 3D?
                    # FaceDetector.get_landmarks returns list of (x,y)
                    # We might need to access results.multi_face_landmarks[0] directly
                    
                    if results.multi_face_landmarks:
                        face_landmarks = results.multi_face_landmarks[0]
                        # Convert to format expected by HeadPoseEstimator if different
                        # HeadPoseEstimator.get_pose takes (landmarks_3d) object usually or list
                        # Let's try passing the landmarks list we got, but we might need raw landmarks
                        # Let's inspect extract_features.py usage:
                        # pitch, yaw, roll = pose_estimator.get_pose(landmarks)
                        # So it accepts the same landmarks list as others.
                        
                        pitch, yaw, roll = pose_estimator.get_pose(landmarks)
                        
                        cv2.putText(frame, f"Pitch: {pitch:.1f}", (10, 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                        cv2.putText(frame, f"Yaw:   {yaw:.1f}", (10, 120),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                        cv2.putText(frame, f"Roll:  {roll:.1f}", (10, 150),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                                   
                except Exception as e:
                    # Head pose might fail occasionally
                    pass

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
