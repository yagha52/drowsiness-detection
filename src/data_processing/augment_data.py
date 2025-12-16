"""
Data Augmentation Script for Drowsiness Detection
Applies rotation, brightness adjustment, and flipping to images
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random

# Configuration
RAW_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
AUGMENTED_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "augmented"

# Augmentation parameters
ROTATION_ANGLES = [-15, -10, 10, 15]  # degrees
BRIGHTNESS_FACTORS = [0.7, 0.85, 1.15, 1.3]  # darker to brighter
FLIP_HORIZONTAL = True

# Number of augmented images per original (set to limit dataset size)
MAX_AUGMENTATIONS_PER_IMAGE = 2  # Randomly select 2 augmentations per image


def rotate_image(image, angle):
    """Rotate image by specified angle"""
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    
    # Get rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Perform rotation
    rotated = cv2.warpAffine(image, rotation_matrix, (width, height),
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated


def adjust_brightness(image, factor):
    """Adjust image brightness by factor"""
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # Adjust V channel (brightness)
    hsv[:, :, 2] = hsv[:, :, 2] * factor
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    
    # Convert back to BGR
    hsv = hsv.astype(np.uint8)
    brightened = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return brightened


def flip_image(image):
    """Flip image horizontally"""
    return cv2.flip(image, 1)


def augment_image(image, aug_type, param=None):
    """Apply single augmentation to image"""
    if aug_type == 'rotate':
        return rotate_image(image, param)
    elif aug_type == 'brightness':
        return adjust_brightness(image, param)
    elif aug_type == 'flip':
        return flip_image(image)
    else:
        return image


def get_augmentation_suffix(aug_type, param=None):
    """Generate suffix for augmented filename"""
    if aug_type == 'rotate':
        return f"_rot{int(param)}"
    elif aug_type == 'brightness':
        return f"_br{int(param*100)}"
    elif aug_type == 'flip':
        return "_flip"
    else:
        return ""


def augment_dataset(dataset_path, output_path, dataset_name):
    """Augment all images in a dataset"""
    print(f"\n{'='*60}")
    print(f"Augmenting {dataset_name}")
    print(f"{'='*60}")
    
    # Find all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(dataset_path.rglob(ext)))
    
    if not image_files:
        print(f"⚠️  No images found in {dataset_path}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Create augmentation list
    augmentations = []
    for angle in ROTATION_ANGLES:
        augmentations.append(('rotate', angle))
    for factor in BRIGHTNESS_FACTORS:
        augmentations.append(('brightness', factor))
    if FLIP_HORIZONTAL:
        augmentations.append(('flip', None))
    
    total_augmented = 0
    failed = 0
    
    # Process each image
    for img_path in tqdm(image_files, desc=f"Processing {dataset_name}"):
        try:
            # Read image
            image = cv2.imread(str(img_path))
            if image is None:
                failed += 1
                continue
            
            # Preserve directory structure
            relative_path = img_path.relative_to(dataset_path)
            output_dir = output_path / relative_path.parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Randomly select augmentations to apply
            selected_augs = random.sample(augmentations, 
                                         min(MAX_AUGMENTATIONS_PER_IMAGE, len(augmentations)))
            
            for aug_type, param in selected_augs:
                # Apply augmentation
                augmented = augment_image(image, aug_type, param)
                
                # Generate output filename
                suffix = get_augmentation_suffix(aug_type, param)
                output_name = img_path.stem + suffix + img_path.suffix
                output_file = output_dir / output_name
                
                # Save augmented image
                cv2.imwrite(str(output_file), augmented)
                total_augmented += 1
                
        except Exception as e:
            print(f"\n❌ Error processing {img_path.name}: {e}")
            failed += 1
    
    print(f"\n✅ Created {total_augmented} augmented images")
    if failed > 0:
        print(f"⚠️  Failed to process {failed} images")


def main():
    """Main augmentation pipeline"""
    print("\n" + "="*60)
    print("DATA AUGMENTATION PIPELINE")
    print("="*60)
    
    # Create output directory
    AUGMENTED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Define datasets to augment
    datasets = [
        (RAW_DATA_DIR / "mrl_eye_dataset", "MRL Eye Dataset"),
        (RAW_DATA_DIR / "drowsiness_dataset", "Driver Drowsiness Dataset"),
        (RAW_DATA_DIR / "yawn_dataset", "Yawn Dataset"),
    ]
    
    # Augment each dataset
    for dataset_path, dataset_name in datasets:
        if dataset_path.exists():
            output_path = AUGMENTED_DATA_DIR / dataset_path.name
            augment_dataset(dataset_path, output_path, dataset_name)
        else:
            print(f"\n⚠️  Dataset not found: {dataset_path}")
    
    print("\n" + "="*60)
    print("✅ AUGMENTATION COMPLETE!")
    print("="*60)
    print(f"\nAugmented data saved to: {AUGMENTED_DATA_DIR}")
    print(f"\nNext steps:")
    print("1. Review augmented images in data/augmented/")
    print("2. Run feature extraction on augmented data if needed")
    print("3. Combine with original features for training")


if __name__ == "__main__":
    main()
