"""
Head Pose Estimator Module

This module estimates head pose (pitch, yaw, roll) from facial landmarks
using the Perspective-n-Point (PnP) algorithm.

Person 1: Feature Extraction
"""

import cv2
import numpy as np


class HeadPoseEstimator:
    """
    Estimates head pose (pitch, yaw, roll) from facial landmarks.
    Uses a more robust approach with better error handling.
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

        # 3D Model Points of a generic human face (in cm)
        # Based on anthropometric measurements
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left Mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype=np.float64)

        # Camera Matrix (improved calculation)
        # Using a more accurate focal length estimation
        focal_length = max(self.img_w, self.img_h)
        center = (self.img_w / 2.0, self.img_h / 2.0)
        self.camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]], dtype=np.float64
        )

        # Distance Coefficients (Assuming no lens distortion)
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # MediaPipe Face Mesh landmark indices
        # These correspond to the model points above
        self.landmark_indices = [1, 152, 33, 263, 61, 291]

    def get_pose(self, landmarks):
        """
        Estimate head pose from landmarks.

        Args:
            landmarks (np.ndarray): Landmarks from MediaPipe (N, 2) or (N, 3).
                                   Expected to be pixel coordinates.

        Returns:
            tuple: (pitch, yaw, roll) in degrees. Returns (0.0, 0.0, 0.0) on error.
        """
        if landmarks is None or len(landmarks) == 0:
            return 0.0, 0.0, 0.0

        try:
            # Extract specific landmarks for the 6 model points
            image_points = []
            for idx in self.landmark_indices:
                if idx < len(landmarks):
                    point = landmarks[idx]
                    # Ensure we have at least x, y coordinates
                    if len(point) >= 2:
                        image_points.append([float(point[0]), float(point[1])])
                    else:
                        return 0.0, 0.0, 0.0
                else:
                    return 0.0, 0.0, 0.0

            image_points = np.array(image_points, dtype=np.float64)

            # Validate image points
            if image_points.shape != (6, 2):
                return 0.0, 0.0, 0.0

            # Check if points are within image bounds
            if np.any(image_points < 0) or \
               np.any(image_points[:, 0] > self.img_w) or \
               np.any(image_points[:, 1] > self.img_h):
                # Points are out of bounds, but try anyway with clipping
                image_points[:, 0] = np.clip(image_points[:, 0], 0, self.img_w - 1)
                image_points[:, 1] = np.clip(image_points[:, 1], 0, self.img_h - 1)

            # Solve PnP with ITERATIVE method
            success, rotation_vector, translation_vector = cv2.solvePnP(
                self.model_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if not success:
                # Try with different method
                success, rotation_vector, translation_vector = cv2.solvePnP(
                    self.model_points,
                    image_points,
                    self.camera_matrix,
                    self.dist_coeffs,
                    flags=cv2.SOLVEPNP_EPNP
                )

                if not success:
                    return 0.0, 0.0, 0.0

            # Convert rotation vector to rotation matrix
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

            # Calculate Euler angles from rotation matrix
            # Using the convention: Pitch (X), Yaw (Y), Roll (Z)
            sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)

            singular = sy < 1e-6

            if not singular:
                pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
                yaw = np.arctan2(-rotation_matrix[2, 0], sy)
                roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
            else:
                pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
                yaw = np.arctan2(-rotation_matrix[2, 0], sy)
                roll = 0

            # Convert from radians to degrees
            pitch = np.degrees(pitch)
            yaw = np.degrees(yaw)
            roll = np.degrees(roll)

            # Normalize angles to reasonable ranges
            # Pitch: -90 (looking down) to +90 (looking up)
            # Yaw: -90 (looking left) to +90 (looking right)
            # Roll: -180 to +180 (head tilt)
            pitch = np.clip(pitch, -90, 90)
            yaw = np.clip(yaw, -90, 90)
            roll = np.clip(roll, -180, 180)

            return float(pitch), float(yaw), float(roll)

        except Exception as e:
            # Silent failure - return neutral pose
            return 0.0, 0.0, 0.0

    def is_looking_away(self, pitch, yaw, roll, threshold=20):
        """
        Determine if the driver is looking away from the road.

        Args:
            pitch (float): Pitch angle in degrees
            yaw (float): Yaw angle in degrees
            roll (float): Roll angle in degrees
            threshold (int): Angle threshold in degrees

        Returns:
            bool: True if driver is looking away
        """
        return abs(pitch) > threshold or abs(yaw) > threshold or abs(roll) > threshold
