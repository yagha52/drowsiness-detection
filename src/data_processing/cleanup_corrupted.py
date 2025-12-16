"""
Cleanup script to remove corrupted zip files

Run this before retrying dataset downloads
"""

import os
from pathlib import Path

# Define paths to corrupted files
base_dir = Path(__file__).parent.parent.parent
corrupted_files = [
    base_dir / "data/raw/drowsiness_dataset/driver-drowsiness-dataset-ddd.zip",
    base_dir / "data/raw/yawn_dataset/yawn-eye-dataset-new.zip"
]

print("🧹 Cleaning up corrupted files...")

for file_path in corrupted_files:
    if file_path.exists():
        try:
            os.remove(file_path)
            print(f"✅ Removed: {file_path.name}")
        except Exception as e:
            print(f"❌ Error removing {file_path.name}: {e}")
    else:
        print(f"ℹ️  File not found: {file_path.name}")

print("\n✅ Cleanup complete! You can now:")
print("1. Retry: python src/data_processing/download_data.py")
print("2. Or download manually from Kaggle website")
