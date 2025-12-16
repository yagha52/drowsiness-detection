"""
Debug script to visualize mouth landmarks and MAR calculation
"""

import cv2
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.face_detector import FaceDetector
from features.mouth_aspect_ratio import calculate_mar

def main():
    print("=" * 60)
    print("MOUTH LANDMARK DEBUG")
    print("=" * 60)
    
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    print("✅ Webcam opened")
    print("\nThis will show:")
    print("  - Numbered mouth landmarks")
    print("  - MAR calculation breakdown")
    print("  - Press 'q' to quit")
    print("=" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w = frame.shape[:2]
        results = detector.detect_face(frame)
        landmarks = detector.get_landmarks(results, (h, w))
        
        if landmarks is not None:
            mouth = detector.get_mouth_landmarks(landmarks)
            
            # Draw mouth landmarks with numbers
            for i, (x, y) in enumerate(mouth):
                cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)
                cv2.putText(frame, str(i), (int(x)+5, int(y)-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            # Calculate MAR and show breakdown
            try:
                mar = calculate_mar(mouth)
                
                # Show the calculation
                from scipy.spatial import distance as dist
                A = dist.euclidean(mouth[1], mouth[7])
                B = dist.euclidean(mouth[2], mouth[6])
                C = dist.euclidean(mouth[3], mouth[5])
                D = dist.euclidean(mouth[0], mouth[4])
                
                y_pos = 30
                cv2.putText(frame, f"MAR: {mar:.3f}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_pos += 30
                cv2.putText(frame, f"A (1-7): {A:.1f}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 25
                cv2.putText(frame, f"B (2-6): {B:.1f}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 25
                cv2.putText(frame, f"C (3-5): {C:.1f}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 25
                cv2.putText(frame, f"D (0-4): {D:.1f}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 25
                cv2.putText(frame, f"Formula: (A+B+C)/(2*D)", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                
                print(f"\rMAR: {mar:.3f} | A:{A:.1f} B:{B:.1f} C:{C:.1f} D:{D:.1f}", end="")
                
            except Exception as e:
                print(f"\nError: {e}")
        
        cv2.imshow('Mouth Debug', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n\nDone!")

if __name__ == "__main__":
    main()
