"""
Eye Aspect Ratio (EAR) Calculator

This module calculates the Eye Aspect Ratio (EAR) to detect eye closure
and drowsiness. EAR decreases when eyes close.

Formula:
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    
Where p1-p6 are eye landmark points.

Reference:
    Soukupová and Čech (2016) - Real-Time Eye Blink Detection using Facial Landmarks

Person 1: Feature Extraction
"""

import numpy as np
from scipy.spatial import distance as dist
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.config import EAR_THRESHOLD, EAR_CONSECUTIVE_FRAMES


def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """
    Calculate Eye Aspect Ratio (EAR)
    
    The eye landmarks should be in this order:
    [0] = left corner
    [1] = top-left
    [2] = top-right  
    [3] = right corner
    [4] = bottom-right
    [5] = bottom-left
    
    Args:
        eye_landmarks: Array of 6 eye landmark coordinates (6, 2)
        
    Returns:
        EAR value (float)
    """
    # Compute the euclidean distances between the vertical eye landmarks
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])  # Top-left to bottom-left
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])  # Top-right to bottom-right
    
    # Compute the euclidean distance between the horizontal eye landmarks
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])  # Left corner to right corner
    
    # Compute the eye aspect ratio
    ear = (A + B) / (2.0 * C)
    
    return ear


def calculate_avg_ear(left_eye: np.ndarray, right_eye: np.ndarray) -> float:
    """
    Calculate average EAR for both eyes
    
    Args:
        left_eye: Left eye landmarks (6, 2)
        right_eye: Right eye landmarks (6, 2)
        
    Returns:
        Average EAR value
    """
    left_ear = calculate_ear(left_eye)
    right_ear = calculate_ear(right_eye)
    
    avg_ear = (left_ear + right_ear) / 2.0
    
    return avg_ear


def is_drowsy(ear: float, threshold: float = EAR_THRESHOLD) -> bool:
    """
    Check if EAR indicates drowsiness (eyes closed)
    
    Args:
        ear: Eye Aspect Ratio value
        threshold: EAR threshold (default from config)
        
    Returns:
        True if drowsy (eyes closed), False otherwise
    """
    return ear < threshold


class EARTracker:
    """
    Track EAR over time to detect sustained eye closure
    
    This helps avoid false positives from normal blinking
    """
    
    def __init__(self, threshold: float = EAR_THRESHOLD, 
                 consecutive_frames: int = EAR_CONSECUTIVE_FRAMES):
        """
        Initialize EAR tracker
        
        Args:
            threshold: EAR threshold for closed eyes
            consecutive_frames: Number of consecutive frames to confirm drowsiness
        """
        self.threshold = threshold
        self.consecutive_frames = consecutive_frames
        self.counter = 0
        self.total_blinks = 0
        self.is_blinking = False
        self.ear_history = []
    
    def update(self, ear: float) -> dict:
        """
        Update tracker with new EAR value
        
        Args:
            ear: Current EAR value
            
        Returns:
            Dictionary with tracking information:
                - 'ear': current EAR
                - 'is_drowsy': whether drowsiness detected
                - 'counter': consecutive frames with closed eyes
                - 'total_blinks': total blinks detected
        """
        # Add to history
        self.ear_history.append(ear)
        if len(self.ear_history) > 100:  # Keep last 100 frames
            self.ear_history.pop(0)
        
        # Check if eyes are closed
        if ear < self.threshold:
            self.counter += 1
            
            # If eyes closed for enough consecutive frames
            if self.counter >= self.consecutive_frames:
                is_drowsy = True
            else:
                is_drowsy = False
        else:
            # Eyes are open
            # Check if this was a blink (eyes were closed briefly)
            if self.counter >= 2 and self.counter < self.consecutive_frames:
                self.total_blinks += 1
            
            self.counter = 0
            is_drowsy = False
        
        return {
            'ear': ear,
            'is_drowsy': is_drowsy,
            'counter': self.counter,
            'total_blinks': self.total_blinks
        }
    
    def get_avg_ear(self, window: int = 30) -> float:
        """
        Get average EAR over recent frames
        
        Args:
            window: Number of recent frames to average
            
        Returns:
            Average EAR
        """
        if not self.ear_history:
            return 0.0
        
        recent = self.ear_history[-window:]
        return np.mean(recent)
    
    def reset(self):
        """Reset tracker"""
        self.counter = 0
        self.total_blinks = 0
        self.ear_history = []


# Example usage
if __name__ == "__main__":
    import cv2
    from face_detector import FaceDetector
    
    # Initialize
    detector = FaceDetector()
    tracker = EARTracker()
    cap = cv2.VideoCapture(0)
    
    print("Press 'q' to quit")
    print(f"EAR Threshold: {EAR_THRESHOLD}")
    print(f"Consecutive Frames: {EAR_CONSECUTIVE_FRAMES}")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        # Detect face
        results = detector.detect_face(frame)
        landmarks = detector.get_landmarks(results, frame.shape[:2])
        
        if landmarks is not None:
            # Get eye landmarks
            left_eye, right_eye = detector.get_eye_landmarks(landmarks)
            
            # Calculate EAR
            ear = calculate_avg_ear(left_eye, right_eye)
            
            # Update tracker
            status = tracker.update(ear)
            
            # Draw eye landmarks
            frame = detector.draw_eye_landmarks(frame, left_eye, right_eye)
            
            # Display information
            cv2.putText(frame, f"EAR: {ear:.3f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.putText(frame, f"Blinks: {status['total_blinks']}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display drowsiness warning
            if status['is_drowsy']:
                cv2.putText(frame, "DROWSY!", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            
            # Draw EAR threshold line
            cv2.putText(frame, f"Threshold: {EAR_THRESHOLD}", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.imshow('EAR Detection', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    
    print(f"\nTotal blinks detected: {tracker.total_blinks}")
