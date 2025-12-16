
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.features.eye_aspect_ratio import calculate_ear, calculate_avg_ear, is_drowsy
from src.features.mouth_aspect_ratio import calculate_mar, is_yawning
from src.features.head_pose import HeadPoseEstimator

class TestEAR:
    def test_calculate_ear(self):
        """Test EAR calculation with known geometry"""
        # Create a synthetic eye (rectangle)
        # Width = 10 (from 0 to 10)
        # Height = 4 (from -2 to 2)
        
        eye_landmarks = np.array([
            [0, 0],   # P1: Left corner
            [3, 2],   # P2: Top-left
            [7, 2],   # P3: Top-right
            [10, 0],  # P4: Right corner
            [7, -2],  # P5: Bottom-right
            [3, -2]   # P6: Bottom-left
        ])
        
        # Vertical distances:
        # P2-P6: sqrt((3-3)^2 + (2-(-2))^2) = 4
        # P3-P5: sqrt((7-7)^2 + (2-(-2))^2) = 4
        # Horizontal distance:
        # P1-P4: sqrt((10-0)^2 + (0-0)^2) = 10
        
        # Expected EAR = (4 + 4) / (2 * 10) = 0.4
        
        ear = calculate_ear(eye_landmarks)
        assert np.isclose(ear, 0.4, atol=1e-5)

    def test_ear_open_vs_closed(self):
        """Test that open eye has higher EAR than closed eye"""
        # Open eye (height 4)
        open_eye = np.array([[0,0], [3,2], [7,2], [10,0], [7,-2], [3,-2]])
        
        # Closed eye (height 0.2)
        closed_eye = np.array([[0,0], [3,0.1], [7,0.1], [10,0], [7,-0.1], [3,-0.1]])
        
        ear_open = calculate_ear(open_eye)
        ear_closed = calculate_ear(closed_eye)
        
        assert ear_open > ear_closed
        assert is_drowsy(ear_closed, threshold=0.25)

class TestMAR:
    def test_calculate_mar(self):
        """Test MAR calculation with known geometry"""
        # Create a synthetic mouth
        # Width = 10
        # Height at corners = 4, center = 6
        
        mouth_landmarks = np.array([
            [0, 0],   # P0: Left corner
            [3, 2],   # P1: Top-left
            [5, 3],   # P2: Top-center
            [7, 2],   # P3: Top-right
            [10, 0],  # P4: Right corner
            [7, -2],  # P5: Bottom-right
            [5, -3],  # P6: Bottom-center
            [3, -2]   # P7: Bottom-left
        ])
        
        # Verticals:
        # P1-P7: 4
        # P2-P6: 6
        # P3-P5: 4
        # Horizontal: 10
        
        # Expected MAR = (4 + 6 + 4) / (2 * 10) = 14 / 20 = 0.7
        
        mar = calculate_mar(mouth_landmarks)
        assert np.isclose(mar, 0.7, atol=1e-5)
        
    def test_yawning_detection(self):
        """Test yawning detection logic"""
        assert is_yawning(0.8, threshold=0.6) == True
        assert is_yawning(0.3, threshold=0.6) == False

class TestHeadPose:
    def test_head_pose_estimator(self):
        """Test head pose estimator initialization and execution"""
        estimator = HeadPoseEstimator(640, 480)
        
        # Mock landmarks (468 points of 0,0) - just to check it runs without crashing
        # Ideally we'd need valid face points to get valid pose, 
        # but solvePnP might fail with degenerate points.
        # Let's provide points that roughly match the model points to get 0,0,0
        
        # Nose (idx 1) -> (320, 240)
        # Chin (idx 152) -> (320, 300) 
        # Left eye (idx 33) -> (280, 220)
        # Right eye (idx 263) -> (360, 220) 
        # Left mouth (idx 61) -> (290, 280)
        # Right mouth (idx 291) -> (350, 280)
        
        # We need a full array of 468 points
        landmarks = np.zeros((468, 2), dtype=int)
        
        # Set specific points
        landmarks[1] = [320, 240]
        landmarks[152] = [320, 300]
        landmarks[33] = [280, 220]
        landmarks[263] = [360, 220]
        landmarks[61] = [290, 280]
        landmarks[291] = [350, 280]
        
        pitch, yaw, roll = estimator.get_pose(landmarks)
        
        assert isinstance(pitch, float)
        assert isinstance(yaw, float)
        assert isinstance(roll, float)

if __name__ == "__main__":
    # Manually run tests if pytest not installed
    print("Running tests...")
    
    t_ear = TestEAR()
    t_ear.test_calculate_ear()
    t_ear.test_ear_open_vs_closed()
    print("EAR Tests Passed")
    
    t_mar = TestMAR()
    t_mar.test_calculate_mar()
    t_mar.test_yawning_detection()
    print("MAR Tests Passed")
    
    t_hp = TestHeadPose()
    t_hp.test_head_pose_estimator()
    print("Head Pose Tests Passed")
    
    print("All tests passed!")
