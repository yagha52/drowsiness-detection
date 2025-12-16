"""
Configuration file for Person 1: Data Processing & Feature Extraction

This file contains all the configuration parameters for:
- Dataset paths
- Feature extraction thresholds
- Image processing parameters
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Base directory
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

# ============================================================================
# DATASET CONFIGURATIONS
# ============================================================================

# Kaggle dataset identifiers
DATASETS = {
    "mrl_eye": "kutaykutlu/drowsiness-detection",
    "drowsiness": "ismailnasri20/driver-drowsiness-dataset-ddd",
    "yawn": "serenaraju/yawn-eye-dataset-new"
}

# Dataset directories
MRL_EYE_DIR = RAW_DATA_DIR / "mrl_eye_dataset"
DROWSINESS_DIR = RAW_DATA_DIR / "drowsiness_dataset"
YAWN_DIR = RAW_DATA_DIR / "yawn_dataset"

# ============================================================================
# IMAGE PROCESSING PARAMETERS
# ============================================================================

# Image dimensions for preprocessing
IMG_WIDTH = 224
IMG_HEIGHT = 224
IMG_CHANNELS = 3

# Face detection confidence threshold
FACE_DETECTION_CONFIDENCE = 0.5

# ============================================================================
# FEATURE EXTRACTION THRESHOLDS
# ============================================================================

# Eye Aspect Ratio (EAR) thresholds
EAR_THRESHOLD = 0.20  # Below this value = eyes closed
EAR_CONSECUTIVE_FRAMES = 3  # Number of consecutive frames for drowsiness

# Mouth Aspect Ratio (MAR) thresholds
MAR_THRESHOLD = 0.8  # Above this value = yawning
MAR_CONSECUTIVE_FRAMES = 3  # Number of consecutive frames for yawn detection

# Head Pose thresholds (in degrees)
HEAD_PITCH_THRESHOLD = 20  # Forward/backward tilt
HEAD_YAW_THRESHOLD = 20    # Left/right turn
HEAD_ROLL_THRESHOLD = 15   # Head tilt to sides

# ============================================================================
# MEDIAPIPE FACE MESH PARAMETERS
# ============================================================================

# MediaPipe Face Mesh settings
MEDIAPIPE_MAX_FACES = 1
MEDIAPIPE_REFINE_LANDMARKS = True
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.5
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5

# Eye landmark indices (MediaPipe 468 landmarks)
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Mouth landmark indices (outer lips for MAR calculation)
# Order: left corner, top-left, top-center, top-right,
#        right corner, bottom-right, bottom-center, bottom-left
# These are the canonical MediaPipe outer-lip points used by the MAR formula.
MOUTH_INDICES = [61, 81, 13, 311, 291, 321, 14, 308]

# Face oval indices for head pose
FACE_OVAL_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                     397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                     172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# ============================================================================
# DATA SPLIT RATIOS
# ============================================================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# DATA AUGMENTATION PARAMETERS
# ============================================================================

AUGMENTATION_CONFIG = {
    "rotation_range": 15,           # Degrees
    "brightness_range": (0.8, 1.2), # Brightness factor
    "horizontal_flip": True,
    "zoom_range": 0.1,
    "width_shift_range": 0.1,
    "height_shift_range": 0.1
}

# ============================================================================
# OUTPUT FILE FORMATS
# ============================================================================

# Feature file names
FEATURES_CSV = FEATURES_DIR / "extracted_features.csv"
FEATURES_NPY = FEATURES_DIR / "extracted_features.npy"
LABELS_NPY = FEATURES_DIR / "labels.npy"

# ============================================================================
# LOGGING
# ============================================================================

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
