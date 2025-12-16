"""
Face Detector Module using MediaPipe Face Mesh

This module provides face detection and facial landmark extraction
using Google's MediaPipe library.

Person 1: Feature Extraction
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Tuple, List
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.config import (
    MEDIAPIPE_MAX_FACES,
    MEDIAPIPE_REFINE_LANDMARKS,
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    MOUTH_INDICES
)


class FaceDetector:
    """
    Face detector using MediaPipe Face Mesh
    
    Detects faces and extracts 468 facial landmarks including:
    - Eye landmarks (for EAR calculation)
    - Mouth landmarks (for MAR calculation)
    - Face oval landmarks (for head pose estimation)
    """
    
    def __init__(self):
        """Initialize MediaPipe Face Mesh"""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=MEDIAPIPE_MAX_FACES,
            refine_landmarks=MEDIAPIPE_REFINE_LANDMARKS,
            min_detection_confidence=MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MEDIAPIPE_MIN_TRACKING_CONFIDENCE
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def detect_face(self, image: np.ndarray) -> Optional[object]:
        """
        Detect face and extract landmarks from image
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            Face mesh results object or None if no face detected
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process image
        results = self.face_mesh.process(image_rgb)
        
        return results
    
    def get_landmarks(self, results: object, image_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        """
        Extract landmark coordinates from results
        
        Args:
            results: MediaPipe face mesh results
            image_shape: Shape of the image (height, width)
            
        Returns:
            Array of landmark coordinates (468, 2) or None
        """
        if not results.multi_face_landmarks:
            return None
        
        # Get first face
        face_landmarks = results.multi_face_landmarks[0]
        
        # Extract coordinates
        h, w = image_shape
        landmarks = []
        
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmarks.append([x, y])
        
        return np.array(landmarks)
    
    def get_eye_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract eye landmarks for EAR calculation
        
        Args:
            landmarks: All facial landmarks (468, 2)
            
        Returns:
            Tuple of (left_eye_landmarks, right_eye_landmarks)
        """
        left_eye = landmarks[LEFT_EYE_INDICES]
        right_eye = landmarks[RIGHT_EYE_INDICES]
        
        return left_eye, right_eye
    
    def get_mouth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract mouth landmarks for MAR calculation
        
        Args:
            landmarks: All facial landmarks (468, 2)
            
        Returns:
            Mouth landmarks array
        """
        mouth = landmarks[MOUTH_INDICES]
        return mouth
    
    def draw_landmarks(self, image: np.ndarray, results: object) -> np.ndarray:
        """
        Draw facial landmarks on image for visualization
        
        Args:
            image: Input image
            results: MediaPipe face mesh results
            
        Returns:
            Image with drawn landmarks
        """
        if not results.multi_face_landmarks:
            return image
        
        annotated_image = image.copy()
        
        for face_landmarks in results.multi_face_landmarks:
            self.mp_drawing.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
            
            # Draw eye contours
            self.mp_drawing.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
            )
        
        return annotated_image
    
    def draw_eye_landmarks(self, image: np.ndarray, left_eye: np.ndarray, right_eye: np.ndarray) -> np.ndarray:
        """
        Draw eye landmarks on image
        
        Args:
            image: Input image
            left_eye: Left eye landmarks
            right_eye: Right eye landmarks
            
        Returns:
            Image with drawn eye landmarks
        """
        annotated_image = image.copy()
        
        # Draw left eye
        for point in left_eye:
            cv2.circle(annotated_image, tuple(point), 2, (0, 255, 0), -1)
        
        # Draw right eye
        for point in right_eye:
            cv2.circle(annotated_image, tuple(point), 2, (0, 255, 0), -1)
        
        return annotated_image
    
    def draw_mouth_landmarks(self, image: np.ndarray, mouth: np.ndarray) -> np.ndarray:
        """
        Draw mouth landmarks on image
        
        Args:
            image: Input image
            mouth: Mouth landmarks
            
        Returns:
            Image with drawn mouth landmarks
        """
        annotated_image = image.copy()
        
        for point in mouth:
            cv2.circle(annotated_image, tuple(point), 2, (255, 0, 0), -1)
        
        return annotated_image
    
    def close(self):
        """Release resources"""
        self.face_mesh.close()


# Example usage
if __name__ == "__main__":
    # Test with webcam
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    
    print("Press 'q' to quit")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        # Detect face
        results = detector.detect_face(frame)
        
        # Draw landmarks
        annotated_frame = detector.draw_landmarks(frame, results)
        
        # Get landmarks
        landmarks = detector.get_landmarks(results, frame.shape[:2])
        
        if landmarks is not None:
            # Get eye and mouth landmarks
            left_eye, right_eye = detector.get_eye_landmarks(landmarks)
            mouth = detector.get_mouth_landmarks(landmarks)
            
            # Draw specific landmarks
            annotated_frame = detector.draw_eye_landmarks(annotated_frame, left_eye, right_eye)
            annotated_frame = detector.draw_mouth_landmarks(annotated_frame, mouth)
            
            cv2.putText(annotated_frame, "Face Detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Face Detection', annotated_frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
