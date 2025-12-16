"""
Mouth Aspect Ratio (MAR) Calculator

This module calculates the Mouth Aspect Ratio (MAR) to detect yawning.
MAR increases when mouth opens (yawning).

Formula:
    MAR = (||p2 - p8|| + ||p3 - p7|| + ||p4 - p6||) / (2 * ||p1 - p5||)
    
Where p1-p8 are mouth landmark points.

Person 1: Feature Extraction
"""

import numpy as np
from scipy.spatial import distance as dist
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.config import MAR_THRESHOLD, MAR_CONSECUTIVE_FRAMES


def calculate_mar(mouth_landmarks: np.ndarray) -> float:
    """
    Calculate Mouth Aspect Ratio (MAR)
    
    The mouth landmarks should be in this order:
    [0] = left corner
    [1] = top-left
    [2] = top-center
    [3] = top-right
    [4] = right corner
    [5] = bottom-right
    [6] = bottom-center
    [7] = bottom-left
    
    Args:
        mouth_landmarks: Array of 8 mouth landmark coordinates (8, 2)
        
    Returns:
        MAR value (float)
    """
    # Compute the euclidean distances between the vertical mouth landmarks
    A = dist.euclidean(mouth_landmarks[1], mouth_landmarks[7])  # Top-left to bottom-left
    B = dist.euclidean(mouth_landmarks[2], mouth_landmarks[6])  # Top-center to bottom-center
    C = dist.euclidean(mouth_landmarks[3], mouth_landmarks[5])  # Top-right to bottom-right
    
    # Compute the euclidean distance between the horizontal mouth landmarks
    D = dist.euclidean(mouth_landmarks[0], mouth_landmarks[4])  # Left corner to right corner
    
    # Compute the mouth aspect ratio
    mar = (A + B + C) / (2.0 * D)
    
    return mar


def is_yawning(mar: float, threshold: float = MAR_THRESHOLD) -> bool:
    """
    Check if MAR indicates yawning (mouth open)
    
    Args:
        mar: Mouth Aspect Ratio value
        threshold: MAR threshold (default from config)
        
    Returns:
        True if yawning (mouth open), False otherwise
    """
    return mar > threshold


class MARTracker:
    """
    Track MAR over time to detect sustained mouth opening (yawning)
    
    This helps distinguish yawning from talking or other mouth movements
    """
    
    def __init__(self, threshold: float = MAR_THRESHOLD,
                 consecutive_frames: int = MAR_CONSECUTIVE_FRAMES):
        """
        Initialize MAR tracker
        
        Args:
            threshold: MAR threshold for yawning
            consecutive_frames: Number of consecutive frames to confirm yawning
        """
        self.threshold = threshold
        self.consecutive_frames = consecutive_frames
        self.counter = 0
        self.total_yawns = 0
        self.is_yawning_now = False
        self.mar_history = []
    
    def update(self, mar: float) -> dict:
        """
        Update tracker with new MAR value
        
        Args:
            mar: Current MAR value
            
        Returns:
            Dictionary with tracking information:
                - 'mar': current MAR
                - 'is_yawning': whether yawning detected
                - 'counter': consecutive frames with open mouth
                - 'total_yawns': total yawns detected
        """
        # Add to history
        self.mar_history.append(mar)
        if len(self.mar_history) > 100:  # Keep last 100 frames
            self.mar_history.pop(0)
        
        # Check if mouth is open (yawning)
        if mar > self.threshold:
            self.counter += 1
            
            # If mouth open for enough consecutive frames
            if self.counter >= self.consecutive_frames:
                # Only count as new yawn if we weren't already yawning
                if not self.is_yawning_now:
                    self.total_yawns += 1
                    self.is_yawning_now = True
                is_yawning = True
            else:
                is_yawning = False
        else:
            # Mouth is closed
            self.counter = 0
            self.is_yawning_now = False
            is_yawning = False
        
        return {
            'mar': mar,
            'is_yawning': is_yawning,
            'counter': self.counter,
            'total_yawns': self.total_yawns
        }
    
    def get_avg_mar(self, window: int = 30) -> float:
        """
        Get average MAR over recent frames
        
        Args:
            window: Number of recent frames to average
            
        Returns:
            Average MAR
        """
        if not self.mar_history:
            return 0.0
        
        recent = self.mar_history[-window:]
        return np.mean(recent)
    
    def get_yawn_frequency(self, time_window: int = 60) -> float:
        """
        Calculate yawn frequency (yawns per minute)
        
        Args:
            time_window: Time window in seconds (default 60 for per minute)
            
        Returns:
            Yawns per minute
        """
        # Assuming 30 FPS, calculate frames in time window
        frames_in_window = time_window * 30
        
        if len(self.mar_history) < frames_in_window:
            return 0.0
        
        # This is a simplified calculation
        # In real implementation, you'd track timestamps
        return self.total_yawns / (len(self.mar_history) / (30 * 60))
    
    def reset(self):
        """Reset tracker"""
        self.counter = 0
        self.total_yawns = 0
        self.is_yawning_now = False
        self.mar_history = []


# Example usage
if __name__ == "__main__":
    import cv2
    from face_detector import FaceDetector
    
    # Initialize
    detector = FaceDetector()
    tracker = MARTracker()
    cap = cv2.VideoCapture(0)
    
    print("Press 'q' to quit")
    print(f"MAR Threshold: {MAR_THRESHOLD}")
    print(f"Consecutive Frames: {MAR_CONSECUTIVE_FRAMES}")
    print("\nTry yawning to test detection!")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        # Detect face
        results = detector.detect_face(frame)
        landmarks = detector.get_landmarks(results, frame.shape[:2])
        
        if landmarks is not None:
            # Get mouth landmarks
            mouth = detector.get_mouth_landmarks(landmarks)
            
            # Calculate MAR
            mar = calculate_mar(mouth)
            
            # Update tracker
            status = tracker.update(mar)
            
            # Draw mouth landmarks
            frame = detector.draw_mouth_landmarks(frame, mouth)
            
            # Display information
            cv2.putText(frame, f"MAR: {mar:.3f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            cv2.putText(frame, f"Yawns: {status['total_yawns']}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Display yawning warning
            if status['is_yawning']:
                cv2.putText(frame, "YAWNING!", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)
            
            # Draw MAR threshold line
            cv2.putText(frame, f"Threshold: {MAR_THRESHOLD}", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.imshow('MAR Detection', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    
    print(f"\nTotal yawns detected: {tracker.total_yawns}")
