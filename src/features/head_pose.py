"""
Head Pose Estimator Module

This module estimates head pose (pitch, yaw, roll) from facial landmarks
using the Perspective-n-Point (PnP) algorithm.

Person 1: Feature Extraction
"""

import cv2
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

class HeadPoseEstimator:
    """
    Estimates head pose (pitch, yaw, roll) from facial landmarks.
    """
    
    def __init__(self, image_width=640, image_height=480):
        """
        Initialize the HeadPoseEstimator.
        
        Args:
            image_width (int): Width of the image.
            image_height (int): Height of the image.
        """
        self.img_w = image_width
        self.img_h = image_height
        
        # 3D Model Points of a generic human face
        # Points: Nose tip, Chin, Left Eye Left Corner, Right Eye Right Corner, Left Mouth Corner, Right Mouth Corner
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left Mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype=np.float64)
        
        # Camera Matrix (Approximate)
        focal_length = self.img_w
        center = (self.img_w / 2, self.img_h / 2)
        self.camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]], dtype=np.float64
        )
        
        # Distance Coefficients (Assuming no lens distortion)
        self.dist_coeffs = np.zeros((4, 1))
        
        # Landmark indices in MediaPipe Face Mesh (468 points)
        # Nose: 1 or 4
        # Chin: 152 or 199
        # Left Eye Left Corner: 33 or 263 (using 33 for left eye outer corner) -> Wait, 33 is left eye. 
        # Using 33 (Left Eye outer), 263 (Right Eye outer), 1 (Nose Tip), 199 (Chin), 61 (Mouth Left), 291 (Mouth Right)
        # Verify indices: 
        # Nose tip: 1
        # Chin: 152
        # Left eye left corner: 33 (outer) or 263 (right eye outer)? No.
        # Left eye: 33 (outer corner), 133 (inner corner)
        # Right eye: 362 (inner corner), 263 (outer corner)
        # Mouth left: 61
        # Mouth right: 291
        
        self.landmark_indices = [1, 152, 33, 263, 61, 291]

    def get_pose(self, landmarks_3d):
        """
        Estimate head pose from landmarks.
        
        Args:
            landmarks_3d (np.ndarray): Landmarks from MediaPipe (N, 3) or (N, 2).
                                       Expected to be normalized or pixel coordinates?
                                       MediaPipe returns normalized coordinates usually, 
                                       but face_detector.get_landmarks returns pixel coords.
        
        Returns:
            tuple: (pitch, yaw, roll) in degrees.
        """
        if landmarks_3d is None or len(landmarks_3d) == 0:
            return None, None, None

        # Extract specific landmarks (Pixel coordinates expected)
        # landmarks_3d is expected to be a list or array of [x, y] or [x, y, z] pixels
        
        try:
            image_points = np.array([
                landmarks_3d[1],   # Nose tip
                landmarks_3d[152], # Chin
                landmarks_3d[33],  # Left eye left corner
                landmarks_3d[263], # Right eye right corner
                landmarks_3d[61],  # Left Mouth corner
                landmarks_3d[291]  # Right mouth corner
            ], dtype=np.float64)
            
            # Since landmarks passed might be [x, y], ensure it works. 
            # If input has Z, just take X, Y. PnP needs 2D image points.
            if image_points.shape[1] > 2:
                image_points = image_points[:, :2]

            # Solve PnP
            success, rotation_vector, translation_vector = cv2.solvePnP(
                self.model_points, 
                image_points, 
                self.camera_matrix, 
                self.dist_coeffs, 
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if not success:
                return 0.0, 0.0, 0.0

            # Convert Rotation Vector to Rotation Matrix
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            
            # Combine to Projection Matrix
            proj_matrix = np.hstack((rotation_matrix, translation_vector))
            
            # Decompose Projection Matrix to Euler Angles
            # Euler angles: pitch (x), yaw (y), roll (z)
            # Formulas from rotation matrix R:
            # sy = sqrt(R00^2 + R10^2)
            # singular = sy < 1e-6
            # if not singular:
            #     x = atan2(R21, R22)
            #     y = atan2(-R20, sy)
            #     z = atan2(R10, R00)
            # else:
            #     x = atan2(-R12, R11)
            #     y = atan2(-R20, sy)
            #     z = 0
            
            # Alternatively use RQ decomposition
            _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
            
            # cv2.decomposeProjectionMatrix result: eulerAngles 3x1 vector (pitch, yaw, roll) in degrees
            pitch, yaw, roll = euler_angles.flatten()
            
            # Adjust coordinate system if necessary to match intuitive head movements
            # Pitch: Looking up/down
            # Yaw: Looking left/right
            # Roll: Tilting head left/right
            
            return pitch, yaw, roll

        except IndexError:
            # If landmarks array doesn't have enough points
            return 0.0, 0.0, 0.0
        except Exception as e:
            print(f"Head pose error: {e}")
            return 0.0, 0.0, 0.0
