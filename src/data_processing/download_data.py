"""
Dataset Download Script for Person 1

This script downloads the required datasets from Kaggle:
1. MRL Eye Dataset
2. Driver Drowsiness Dataset
3. Yawn Dataset

Prerequisites:
- Kaggle API installed (pip install kaggle)
- Kaggle API token configured (~/.kaggle/kaggle.json)
"""

import os
import sys
import zipfile
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.config import RAW_DATA_DIR, DATASETS


def check_kaggle_setup():
    """Check if Kaggle API is properly configured"""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if not kaggle_json.exists():
        print("❌ Kaggle API token not found!")
        print("\nPlease follow these steps:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Scroll to 'API' section")
        print("3. Click 'Create New API Token'")
        print("4. Save kaggle.json to:", kaggle_dir)
        return False
    
    print("✅ Kaggle API token found")
    return True


def download_dataset(dataset_name, dataset_id, output_dir):
    """
    Download a dataset from Kaggle
    
    Args:
        dataset_name: Name of the dataset (for display)
        dataset_id: Kaggle dataset identifier
        output_dir: Directory to save the dataset
    """
    print(f"\n{'='*60}")
    print(f"📥 Downloading {dataset_name}...")
    print(f"{'='*60}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download using Kaggle API
    try:
        import kaggle
        kaggle.api.dataset_download_files(
            dataset_id,
            path=str(output_dir),
            unzip=True,
            quiet=False
        )
        print(f"✅ {dataset_name} downloaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error downloading {dataset_name}: {e}")
        return False


def verify_download(dataset_dir, dataset_name):
    """Verify that dataset was downloaded correctly"""
    if not dataset_dir.exists():
        print(f"❌ {dataset_name} directory not found")
        return False
    
    # Count files
    files = list(dataset_dir.rglob("*"))
    file_count = len([f for f in files if f.is_file()])
    
    if file_count == 0:
        print(f"❌ {dataset_name} appears to be empty")
        return False
    
    print(f"✅ {dataset_name} verified: {file_count} files found")
    return True


def main():
    """Main function to download all datasets"""
    print("="*60)
    print("🚀 DATASET DOWNLOAD SCRIPT - PERSON 1")
    print("="*60)
    
    # Check Kaggle setup
    if not check_kaggle_setup():
        return
    
    # Create raw data directory
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download datasets
    datasets_info = [
        ("MRL Eye Dataset", DATASETS["mrl_eye"], RAW_DATA_DIR / "mrl_eye_dataset"),
        ("Driver Drowsiness Dataset", DATASETS["drowsiness"], RAW_DATA_DIR / "drowsiness_dataset"),
        ("Yawn Dataset", DATASETS["yawn"], RAW_DATA_DIR / "yawn_dataset")
    ]
    
    success_count = 0
    
    for name, dataset_id, output_dir in datasets_info:
        if download_dataset(name, dataset_id, output_dir):
            if verify_download(output_dir, name):
                success_count += 1
    
    # Summary
    print("\n" + "="*60)
    print("📊 DOWNLOAD SUMMARY")
    print("="*60)
    print(f"✅ Successfully downloaded: {success_count}/{len(datasets_info)} datasets")
    
    if success_count == len(datasets_info):
        print("\n🎉 All datasets downloaded successfully!")
        print("\nNext steps:")
        print("1. Run data exploration: jupyter notebook notebooks/01_data_exploration.ipynb")
        print("2. Preprocess data: python src/data_processing/preprocess.py")
    else:
        print("\n⚠️  Some datasets failed to download. Please check the errors above.")


if __name__ == "__main__":
    main()
