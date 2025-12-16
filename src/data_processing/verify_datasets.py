"""
Verify that datasets are properly downloaded and extracted

Run this after manual download to check everything is ready
"""

import os
from pathlib import Path

# Base directory
base_dir = Path(__file__).parent.parent.parent
data_dir = base_dir / "data" / "raw"

# Dataset directories
datasets = {
    "MRL Eye Dataset": data_dir / "mrl_eye_dataset",
    "Driver Drowsiness Dataset": data_dir / "drowsiness_dataset",
    "Yawn Dataset": data_dir / "yawn_dataset"
}

print("="*60)
print("🔍 DATASET VERIFICATION")
print("="*60)

all_ready = True

for name, path in datasets.items():
    print(f"\n📂 Checking {name}...")
    
    if not path.exists():
        print(f"   ❌ Directory not found: {path}")
        all_ready = False
        continue
    
    # Count files (recursively)
    files = list(path.rglob("*"))
    image_files = [f for f in files if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
    
    if len(image_files) == 0:
        print(f"   ❌ No image files found")
        print(f"   💡 Make sure to extract the ZIP file!")
        all_ready = False
    else:
        print(f"   ✅ Found {len(image_files):,} image files")
        
        # Check for subdirectories
        subdirs = [d for d in path.iterdir() if d.is_dir() and not d.name.startswith('.')]
        if subdirs:
            print(f"   📁 Subdirectories: {', '.join([d.name for d in subdirs[:5]])}")

print("\n" + "="*60)

if all_ready:
    print("🎉 ALL DATASETS READY!")
    print("\nNext steps:")
    print("1. jupyter notebook notebooks/01_data_exploration.ipynb")
    print("2. python src/features/extract_features.py")
else:
    print("⚠️  SOME DATASETS ARE MISSING OR NOT EXTRACTED")
    print("\nPlease:")
    print("1. Download missing datasets from Kaggle")
    print("2. Extract ZIP files to the correct folders")
    print("3. Run this script again to verify")

print("="*60)
