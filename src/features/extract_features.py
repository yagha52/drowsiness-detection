"""
Feature Extraction Script - Person 1

This script processes all images from the datasets and extracts:
- Eye Aspect Ratio (EAR)
- Mouth Aspect Ratio (MAR)
- Head Pose (pitch, yaw, roll) - TODO

Outputs a CSV file with all features for Person 2 to use.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.features.face_detector import FaceDetector
from src.features.eye_aspect_ratio import calculate_avg_ear
from src.features.mouth_aspect_ratio import calculate_mar
from src.utils.config import RAW_DATA_DIR, FEATURES_DIR
from src.features.head_pose import HeadPoseEstimator

def extract_features_from_image(image_path, detector):
    """
    Extract features from a single image
    
    Args:
        image_path: Path to image file
        detector: FaceDetector instance
        
    Returns:
        Dictionary with features or None if face not detected
    """
    # Read image
    image = cv2.imread(str(image_path))
    
    if image is None:
        return None
    
    # Detect face
    results = detector.detect_face(image)
    landmarks = detector.get_landmarks(results, image.shape[:2])
    
    if landmarks is None:
        return None
    
    try:
        # Extract eye landmarks and calculate EAR
        left_eye, right_eye = detector.get_eye_landmarks(landmarks)
        ear = calculate_avg_ear(left_eye, right_eye)
        
        # Extract mouth landmarks and calculate MAR
        mouth = detector.get_mouth_landmarks(landmarks)
        mar = calculate_mar(mouth)
        
        # Head Pose Estimation
        h, w = image.shape[:2]
        pose_estimator = HeadPoseEstimator(w, h)
        pitch, yaw, roll = pose_estimator.get_pose(landmarks)
        
        return {
            'image_path': str(image_path),
            'ear': ear,
            'mar': mar,
            'pitch': pitch,
            'yaw': yaw,
            'roll': roll
        }
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def get_label_from_path(image_path):
    """
    Determine label and feature type from image path
    
    Returns:
        tuple: (label, feature_type, split)
        - label: 0 = alert/awake/open/no_yawn, 1 = drowsy/closed/yawn
        - feature_type: 'eye' or 'mouth' or 'face'
        - split: 'train' or 'test' or 'unknown'
    """
    path_str = str(image_path).lower()
    parent = image_path.parent.name.lower()
    
    # Determine split (train/test)
    if 'train' in path_str:
        split = 'train'
    elif 'test' in path_str:
        split = 'test'
    else:
        split = 'unknown'
    
    # Determine feature type and label
    if 'closed' in parent:
        return 1, 'eye', split  # Closed eyes = drowsy
    elif 'open' in parent:
        return 0, 'eye', split  # Open eyes = alert
    elif 'yawn' in parent and 'no_yawn' not in parent:
        return 1, 'mouth', split  # Yawning = drowsy
    elif 'no_yawn' in parent or 'no yawn' in parent:
        return 0, 'mouth', split  # Not yawning = alert
    elif 'drowsy' in path_str:
        return 1, 'face', split  # Full face drowsy
    elif 'alert' in path_str:
        return 0, 'face', split  # Full face alert
    else:
        # Default: try to infer from path
        if any(word in path_str for word in ['drowsy', 'closed', 'yawn', 'sleepy']):
            return 1, 'unknown', split
        else:
            return 0, 'unknown', split


def process_dataset(dataset_dir, dataset_name, detector):
    """
    Process all images in a dataset
    
    Args:
        dataset_dir: Path to dataset directory
        dataset_name: Name of dataset for logging
        detector: FaceDetector instance
        
    Returns:
        List of feature dictionaries
    """
    print(f"\n{'='*60}")
    print(f"Processing {dataset_name}")
    print(f"{'='*60}")
    
    # Find all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(dataset_dir.rglob(ext))
    
    print(f"Found {len(image_files)} images")
    
    features_list = []
    failed_count = 0
    
    # Process each image with progress bar
    for image_path in tqdm(image_files, desc=f"Extracting features"):
        features = extract_features_from_image(image_path, detector)
        
        if features is not None:
            # Add label, feature type, and split
            label, feature_type, split = get_label_from_path(image_path)
            features['label'] = label
            features['feature_type'] = feature_type
            features['split'] = split
            features['dataset'] = dataset_name
            features_list.append(features)
        else:
            failed_count += 1
    
    print(f"✅ Successfully processed: {len(features_list)} images")
    print(f"❌ Failed (no face detected): {failed_count} images")
    
    return features_list


def main():
    """Main function to extract features from all datasets"""
    
    print("="*60)
    print("🚀 FEATURE EXTRACTION - PERSON 1")
    print("="*60)
    
    # Initialize face detector
    print("\nInitializing face detector...")
    detector = FaceDetector()
    
    # Define datasets to process
    datasets = [
        (RAW_DATA_DIR / "mrl_eye_dataset", "MRL_Eye"),
        (RAW_DATA_DIR / "drowsiness_dataset", "Drowsiness"),
        (RAW_DATA_DIR / "yawn_dataset", "Yawn")
    ]
    
    all_features = []
    
    # Process each dataset
    for dataset_dir, dataset_name in datasets:
        if dataset_dir.exists():
            features = process_dataset(dataset_dir, dataset_name, detector)
            all_features.extend(features)
        else:
            print(f"\n⚠️  {dataset_name} not found at {dataset_dir}")
            print(f"   Skipping...")
    
    # Convert to DataFrame
    print(f"\n{'='*60}")
    print("📊 CREATING FEATURE FILE")
    print(f"{'='*60}")
    
    df = pd.DataFrame(all_features)
    
    print(f"\nTotal samples: {len(df)}")
    print(f"\nFeature columns: {list(df.columns)}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts())
    print(f"\nFeature type distribution:")
    print(df['feature_type'].value_counts())
    print(f"\nSplit distribution:")
    print(df['split'].value_counts())
    print(f"\nDataset distribution:")
    print(df['dataset'].value_counts())
    
    # Create features directory if it doesn't exist
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    csv_path = FEATURES_DIR / "extracted_features.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Features saved to: {csv_path}")
    
    # Also save as numpy arrays (optional - for Person 2)
    features_array = df[['ear', 'mar', 'pitch', 'yaw', 'roll']].values
    labels_array = df['label'].values
    
    np.save(FEATURES_DIR / "features.npy", features_array)
    np.save(FEATURES_DIR / "labels.npy", labels_array)
    print(f"✅ NumPy arrays saved to: {FEATURES_DIR}")
    
    # Summary statistics
    print(f"\n{'='*60}")
    print("📈 FEATURE STATISTICS")
    print(f"{'='*60}")
    print(df[['ear', 'mar']].describe())
    
    print(f"\n{'='*60}")
    print("🎉 FEATURE EXTRACTION COMPLETE!")
    print(f"{'='*60}")
    print("\nNext steps:")
    print("1. Review the feature file: data/features/extracted_features.csv")
    print("2. Create feature analysis notebook: notebooks/02_feature_analysis.ipynb")
    print("3. Share features with Person 2 for model training")
    
    # Close detector
    detector.close()


if __name__ == "__main__":
    main()
