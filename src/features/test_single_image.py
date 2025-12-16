"""
Test feature extraction on a single image file

This tests the feature extraction without needing a webcam
"""

import cv2
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.features.face_detector import FaceDetector
from src.features.eye_aspect_ratio import calculate_avg_ear
from src.features.mouth_aspect_ratio import calculate_mar


def test_on_image(image_path):
    """Test feature extraction on a single image"""
    
    print("="*60)
    print("🧪 TESTING FEATURE EXTRACTION ON IMAGE")
    print("="*60)
    
    # Read image
    print(f"\n📂 Loading image: {image_path}")
    image = cv2.imread(str(image_path))
    
    if image is None:
        print("❌ Could not load image!")
        return
    
    print(f"✅ Image loaded: {image.shape}")
    
    # Initialize detector
    print("\n🔍 Initializing face detector...")
    detector = FaceDetector()
    
    # Detect face
    print("🔍 Detecting face...")
    results = detector.detect_face(image)
    landmarks = detector.get_landmarks(results, image.shape[:2])
    
    if landmarks is None:
        print("❌ No face detected in image!")
        print("💡 Try with a different image that has a clear face")
        detector.close()
        return
    
    print(f"✅ Face detected! Found {len(landmarks)} landmarks")
    
    # Extract features
    print("\n📊 Extracting features...")
    
    try:
        # Get eye landmarks and calculate EAR
        left_eye, right_eye = detector.get_eye_landmarks(landmarks)
        ear = calculate_avg_ear(left_eye, right_eye)
        print(f"✅ EAR (Eye Aspect Ratio): {ear:.4f}")
        
        if ear < 0.25:
            print("   👁️  Eyes appear CLOSED")
        else:
            print("   👁️  Eyes appear OPEN")
        
        # Get mouth landmarks and calculate MAR
        mouth = detector.get_mouth_landmarks(landmarks)
        mar = calculate_mar(mouth)
        print(f"✅ MAR (Mouth Aspect Ratio): {mar:.4f}")
        
        if mar > 0.6:
            print("   😮 Mouth appears OPEN (yawning)")
        else:
            print("   😐 Mouth appears CLOSED")
        
        print("\n" + "="*60)
        print("🎉 FEATURE EXTRACTION SUCCESSFUL!")
        print("="*60)
        print("\n✅ The features are working correctly!")
        print("✅ You can now run feature extraction on all datasets")
        
        # Save annotated image
        output_path = Path("test_output.jpg")
        annotated = detector.draw_landmarks(image, results)
        cv2.imwrite(str(output_path), annotated)
        print(f"\n💾 Annotated image saved to: {output_path}")
        
    except Exception as e:
        print(f"❌ Error extracting features: {e}")
    
    detector.close()


if __name__ == "__main__":
    # Try to find a sample image from datasets
    data_dir = Path(__file__).parent.parent.parent / "data" / "raw"
    
    # Look for any image in the datasets
    sample_image = None
    
    for dataset_dir in data_dir.iterdir():
        if dataset_dir.is_dir():
            images = list(dataset_dir.rglob("*.jpg"))
            if not images:
                images = list(dataset_dir.rglob("*.png"))
            
            if images:
                sample_image = images[0]
                break
    
    if sample_image:
        print(f"Found sample image: {sample_image.name}")
        test_on_image(sample_image)
    else:
        print("❌ No images found in datasets!")
        print("Please download and extract datasets first.")
        print("\nOr specify an image path:")
        print("python src/features/test_single_image.py path/to/image.jpg")
