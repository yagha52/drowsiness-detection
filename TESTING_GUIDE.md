# 🧪 Complete Testing Guide - Pre-Submission Checklist

This guide will walk you through testing every component of your drowsiness detection system to ensure everything is working perfectly before submission.

---

## ⏱️ Estimated Time: 2-3 hours total

- Setup & Environment: 10 minutes
- Feature Extraction Test: 5 minutes
- Model Training: 1-2 hours (depending on dataset size)
- Real-Time Detection: 10 minutes
- Final Verification: 10 minutes

---

## 📋 Pre-Testing Checklist

Before starting, make sure you have:
- [ ] Python 3.8 or higher installed
- [ ] Your dataset downloaded (or access to download it)
- [ ] A working webcam (for real-time testing)
- [ ] At least 5GB free disk space
- [ ] 8GB RAM (recommended for training)

---

## STEP 1: Environment Setup Verification (10 min)

### 1.1 Create and Activate Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On Linux/Mac:
source venv/bin/activate

# You should see (venv) in your terminal prompt
```

**Expected Result:** Your terminal prompt shows `(venv)`

---

### 1.2 Install Dependencies

```bash
pip install -r requirements.txt
```

**Expected Result:**
```
Successfully installed opencv-python-4.x.x mediapipe-0.x.x tensorflow-2.x.x ...
```

**Troubleshooting:**
- If TensorFlow fails: Try `pip install tensorflow-cpu`
- If MediaPipe fails: Try `pip install mediapipe --no-cache-dir`

---

### 1.3 Verify Python Imports

```bash
python -c "import cv2, mediapipe, tensorflow, sklearn, numpy, pandas; print('✅ All imports successful!')"
```

**Expected Result:**
```
✅ All imports successful!
```

**If it fails:** Reinstall the failing package specifically

---

### 1.4 Check Project Structure

```bash
# On Windows (PowerShell):
tree /F

# On Linux/Mac:
tree -L 2

# Or just list directories:
ls -la
```

**Expected Result:** You should see:
```
drowsiness-detection/
├── data/
├── models/
├── src/
├── notebooks/
├── tests/
├── requirements.txt
├── README.md
├── demo.py
└── TESTING_GUIDE.md (this file)
```

---

## STEP 2: Feature Extraction Test (5 min)

### 2.1 Test Individual Feature Modules

**Test 1: Face Detector**
```bash
python -c "
import sys
sys.path.insert(0, 'src')
from features.face_detector import FaceDetector
detector = FaceDetector()
print('✅ Face Detector initialized successfully!')
detector.close()
"
```

**Expected Result:**
```
✅ Face Detector initialized successfully!
```

---

**Test 2: EAR Calculation**
```bash
python -c "
import sys
import numpy as np
sys.path.insert(0, 'src')
from features.eye_aspect_ratio import calculate_avg_ear

# Create fake eye landmarks (6 points per eye)
left_eye = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [2, 1], [1, 1]])
right_eye = np.array([[5, 0], [6, 0], [7, 0], [8, 0], [7, 1], [6, 1]])

ear = calculate_avg_ear(left_eye, right_eye)
print(f'✅ EAR calculation working! EAR = {ear:.4f}')
"
```

**Expected Result:**
```
✅ EAR calculation working! EAR = 0.xxxx
```

---

**Test 3: MAR Calculation**
```bash
python -c "
import sys
import numpy as np
sys.path.insert(0, 'src')
from features.mouth_aspect_ratio import calculate_mar

# Create fake mouth landmarks (8 points)
mouth = np.array([[0, 0], [1, 1], [2, 1], [3, 1], [4, 0], [3, -1], [2, -1], [1, -1]])

mar = calculate_mar(mouth)
print(f'✅ MAR calculation working! MAR = {mar:.4f}')
"
```

**Expected Result:**
```
✅ MAR calculation working! MAR = 0.xxxx
```

---

**Test 4: Head Pose Estimation**
```bash
python -c "
import sys
import numpy as np
sys.path.insert(0, 'src')
from features.head_pose import HeadPoseEstimator

estimator = HeadPoseEstimator(640, 480)
print('✅ Head Pose Estimator initialized successfully!')

# Create fake landmarks (468 points)
landmarks = np.random.rand(468, 2) * 100

pitch, yaw, roll = estimator.get_pose(landmarks)
print(f'✅ Head pose calculation working!')
print(f'   Pitch: {pitch:.2f}°, Yaw: {yaw:.2f}°, Roll: {roll:.2f}°')
"
```

**Expected Result:**
```
✅ Head Pose Estimator initialized successfully!
✅ Head pose calculation working!
   Pitch: X.XX°, Yaw: X.XX°, Roll: X.XX°
```

**Important:** Values should NOT all be 0.0 (this was the old bug!)

---

### 2.2 Run Unit Tests

```bash
pytest tests/test_features.py -v
```

**Expected Result:**
```
tests/test_features.py::TestEAR::test_ear_calculation PASSED
tests/test_features.py::TestMAR::test_mar_calculation PASSED
tests/test_features.py::TestHeadPose::test_head_pose_init PASSED

============== 3 passed in 1.23s ==============
```

**If pytest not found:**
```bash
pip install pytest
```

---

### 2.3 Test Feature Extraction on Sample (OPTIONAL if you have dataset)

**If you have downloaded the dataset:**

```bash
# This will process a few images as a test
python -c "
import sys
from pathlib import Path
sys.path.insert(0, 'src')

from features.face_detector import FaceDetector
from features.extract_features import extract_features_from_image

detector = FaceDetector()

# Find one image from your dataset
data_dir = Path('data/raw')
images = list(data_dir.rglob('*.jpg'))[:1]  # Just test 1 image

if images:
    result = extract_features_from_image(images[0], detector)
    if result:
        print('✅ Feature extraction working!')
        print(f'   EAR: {result[\"ear\"]:.4f}')
        print(f'   MAR: {result[\"mar\"]:.4f}')
        print(f'   Pitch: {result[\"pitch\"]:.2f}°')
        print(f'   Yaw: {result[\"yaw\"]:.2f}°')
        print(f'   Roll: {result[\"roll\"]:.2f}°')
    else:
        print('❌ No face detected in image')
else:
    print('⚠️  No images found in data/raw/')
    print('   (This is OK if you haven\'t downloaded datasets yet)')

detector.close()
"
```

**Expected Result:**
```
✅ Feature extraction working!
   EAR: 0.xxxx
   MAR: 0.xxxx
   Pitch: xx.xx°
   Yaw: xx.xx°
   Roll: xx.xx°
```

---

## STEP 3: Model Training Test (1-2 hours)

### 3.1 Check if Features File Exists

```bash
# Check if features have been extracted
ls -lh data/features/extracted_features.csv
```

**If file doesn't exist:**
```bash
# You need to extract features first
# This requires downloaded datasets
python src/data_processing/download_data.py  # Download datasets
python src/features/extract_features.py      # Extract features
```

---

### 3.2 Quick Feature File Validation

```bash
python -c "
import pandas as pd
from pathlib import Path

csv_path = Path('data/features/extracted_features.csv')

if csv_path.exists():
    df = pd.read_csv(csv_path)
    print(f'✅ Features file found!')
    print(f'   Samples: {len(df):,}')
    print(f'   Features: {list(df.columns)}')
    print(f'\\n   Class distribution:')
    print(df['label'].value_counts())
else:
    print('❌ Features file not found!')
    print('   Run: python src/features/extract_features.py')
"
```

**Expected Result:**
```
✅ Features file found!
   Samples: 91,730
   Features: ['image_path', 'ear', 'mar', 'pitch', 'yaw', 'roll', 'label', ...]

   Class distribution:
label
1    85614
0     6116
Name: count, dtype: int64
```

---

### 3.3 Train All Models (THIS IS THE BIG ONE!)

```bash
python src/models/train_all_models.py
```

**This will take 1-2 hours depending on your dataset size and CPU.**

**Expected Output (abbreviated):**
```
================================================================================
LOADING DATA
================================================================================
✅ Loaded 91,730 samples
Features shape: (91730, 5)
...

================================================================================
1. TRAINING RANDOM FOREST
================================================================================
Running GridSearchCV...
✅ Best parameters: {...}
📊 Test Accuracy: 0.9876 (98.76%)
...

================================================================================
2. TRAINING SUPPORT VECTOR MACHINE (SVM)
================================================================================
Training SVM with RBF kernel...
📊 Test Accuracy: 0.8923 (89.23%)
...

================================================================================
3. TRAINING SEQUENTIAL NEURAL NETWORK (NN)
================================================================================
Model architecture:
_________________________________________________________________
 Layer (type)                Output Shape              Param #
=================================================================
...
Epoch 1/100
...
📊 Test Accuracy: 0.9845 (98.45%)
...

================================================================================
4. TRAINING CONVOLUTIONAL NEURAL NETWORK (CNN)
================================================================================
Training...
Epoch 1/100
...
📊 Test Accuracy: 0.9812 (98.12%)
...

================================================================================
MODEL COMPARISON
================================================================================

           Model  Accuracy  F1-Score
   Random Forest    0.9876    0.9875
             SVM    0.8923    0.8845
  Neural Network    0.9845    0.9843
             CNN    0.9812    0.9809

🏆 Best Model: Random Forest (Accuracy: 0.9876)

================================================================================
🎉 TRAINING COMPLETE!
================================================================================
```

**Watch for:**
- ✅ All 4 models train without errors
- ✅ Accuracies are reasonable (>85% for all)
- ✅ Confusion matrices are saved
- ✅ Model files are created

---

### 3.4 Verify Model Files Created

```bash
# Check all model directories
ls -lh models/random_forest/
ls -lh models/svm/
ls -lh models/neural_network/
ls -lh models/cnn/

# Check comparison files
ls -lh models/model_comparison.*
```

**Expected Result:**
```
models/random_forest/
  rf_model_optimized.pkl (~98 MB)
  confusion_matrix.png

models/svm/
  svm_model.pkl (~2 MB)
  scaler.pkl (~1 KB)
  confusion_matrix.png

models/neural_network/
  nn_model.keras (~1 MB)
  scaler.pkl (~1 KB)
  confusion_matrix.png
  training_history.png

models/cnn/
  cnn_model.keras (~1 MB)
  confusion_matrix.png
  training_history.png

models/
  model_comparison.csv
  model_comparison.png
```

**All these files should exist!**

---

### 3.5 View Model Comparison

```bash
cat models/model_comparison.csv
```

**Expected Result:**
```
Model,Accuracy,F1-Score
Random Forest,0.9876,0.9875
SVM,0.8923,0.8845
Neural Network,0.9845,0.9843
CNN,0.9812,0.9809
```

**✅ Success criteria:**
- All 4 models have accuracies > 0.85
- Random Forest typically has highest accuracy
- All files are created without errors

---

## STEP 4: Real-Time Detection Test (10 min)

Now test the real-time detection with each model!

### 4.1 Test with Random Forest

```bash
python src/detection/realtime_detector.py --model rf
```

**What to check:**
```
============================================================
REAL-TIME DROWSINESS DETECTION
============================================================
Model: RF
Initializing MediaPipe Face Mesh...
✅ Face detector initialized!
✅ Model loaded: RF

Opening webcam...
✅ Webcam opened: 640x480

Controls:
  - Press 'q' to quit
  - Press 's' to show/hide landmarks
============================================================
```

**In the webcam window, verify:**
- [ ] Your face is detected (landmarks appear if you press 's')
- [ ] EAR value shows (should be ~0.25-0.35 when eyes open)
- [ ] MAR value shows (should be ~0.3-0.6 when mouth closed)
- [ ] Pitch shows (should change when you look up/down)
- [ ] Yaw shows (should change when you look left/right)
- [ ] Roll shows (should change when you tilt head)
- [ ] Status shows "ALERT" when you're alert
- [ ] Status shows "DROWSY" when you close eyes or yawn
- [ ] Audio alert sounds when drowsy (may need to trigger by closing eyes for 2-3 seconds)
- [ ] Frame counter increases
- [ ] Detection rate shows percentage

**Test scenarios:**
1. Normal state → Should show ALERT
2. Close eyes for 2-3 seconds → Should show DROWSY + audio alert
3. Yawn → Should show DROWSY
4. Look away (turn head) → Head pose angles change
5. Press 's' → Landmarks toggle on/off
6. Press 'q' → Program exits cleanly

Press 'q' to quit, then test the next model.

---

### 4.2 Test with SVM

```bash
python src/detection/realtime_detector.py --model svm
```

**Expected:**
```
Model: SVM
✅ Face detector initialized!
✅ Model loaded: SVM
```

Repeat the same test scenarios above.

**Note:** SVM may be slightly less accurate than RF, so you might see more false positives/negatives. This is expected.

---

### 4.3 Test with Neural Network

```bash
python src/detection/realtime_detector.py --model nn
```

**Expected:**
```
Model: NN
✅ Face detector initialized!
✅ Model loaded: NN
```

**Note:** First prediction may be slower (TensorFlow initialization), then it should be fast.

Repeat the same test scenarios.

---

### 4.4 Test with CNN

```bash
python src/detection/realtime_detector.py --model cnn
```

**Expected:**
```
Model: CNN
✅ Face detector initialized!
✅ Model loaded: CNN
```

Repeat the same test scenarios.

---

### 4.5 Quick Demo Test (Alternative Quick Test)

```bash
python demo.py
```

This should launch the demo with the default RF model.

**For image testing (if you have a test image):**
```bash
python demo.py path/to/test_image.jpg
```

---

## STEP 5: Integration Test (5 min)

### 5.1 Test realtime_features.py

```bash
python src/detection/realtime_features.py
```

**Expected:**
- Window opens showing webcam
- EAR value displayed (green if >0.25, red if <0.25)
- MAR value displayed (green if <0.75, red if >0.75)
- Face landmarks drawn on face
- Press 'q' to quit

This tests feature extraction without model prediction.

---

### 5.2 Verify All Features Return Non-Zero Values

While realtime_features.py is running, observe:

- [ ] EAR changes when you blink (should go from ~0.3 to ~0.1-0.15)
- [ ] MAR changes when you open mouth (should go from ~0.3 to >1.0)
- [ ] **IMPORTANT:** Head pose values are NOT all 0.0
  - Pitch changes when you look up/down
  - Yaw changes when you look left/right
  - Roll changes when you tilt head

**If head pose is all 0.0:** Something is wrong with the fix!

---

## STEP 6: Final Verification Checklist

### 6.1 File Completeness Check

Run this verification script:

```bash
python -c "
from pathlib import Path

files_to_check = {
    'Source Code': [
        'src/features/face_detector.py',
        'src/features/eye_aspect_ratio.py',
        'src/features/mouth_aspect_ratio.py',
        'src/features/head_pose.py',
        'src/features/extract_features.py',
        'src/models/train_all_models.py',
        'src/detection/realtime_detector.py',
        'src/detection/realtime_features.py',
        'src/utils/config.py',
    ],
    'Models (after training)': [
        'models/random_forest/rf_model_optimized.pkl',
        'models/svm/svm_model.pkl',
        'models/neural_network/nn_model.keras',
        'models/cnn/cnn_model.keras',
        'models/model_comparison.csv',
    ],
    'Documentation': [
        'README.md',
        'requirements.txt',
        'IMPLEMENTATION_COMPLETE.txt',
        'QUICK_START.md',
        'TESTING_GUIDE.md',
    ],
    'Visualizations': [
        'models/random_forest/confusion_matrix.png',
        'models/svm/confusion_matrix.png',
        'models/neural_network/confusion_matrix.png',
        'models/cnn/confusion_matrix.png',
        'models/model_comparison.png',
    ]
}

print('='*60)
print('FILE COMPLETENESS CHECK')
print('='*60)

all_present = True
for category, files in files_to_check.items():
    print(f'\\n{category}:')
    for file in files:
        exists = Path(file).exists()
        status = '✅' if exists else '❌'
        print(f'  {status} {file}')
        if not exists:
            all_present = False

print('\\n' + '='*60)
if all_present:
    print('✅ ALL FILES PRESENT - READY FOR SUBMISSION!')
else:
    print('❌ MISSING FILES - Complete training first')
print('='*60)
"
```

---

### 6.2 Performance Metrics Check

```bash
python -c "
import pandas as pd
from pathlib import Path

csv_path = Path('models/model_comparison.csv')

if csv_path.exists():
    df = pd.read_csv(csv_path)
    print('='*60)
    print('MODEL PERFORMANCE SUMMARY')
    print('='*60)
    print()
    print(df.to_string(index=False))
    print()
    print('✅ Minimum Requirements:')
    print('   - All accuracies > 85%:', (df['Accuracy'] > 0.85).all())
    print('   - Best model > 95%:', df['Accuracy'].max() > 0.95)
    print('   - All 4 models present:', len(df) == 4)
    print('='*60)
else:
    print('❌ Model comparison file not found!')
    print('   Run: python src/models/train_all_models.py')
"
```

---

### 6.3 Dependencies Check

```bash
pip list | grep -E "opencv|mediapipe|tensorflow|scikit-learn|pandas|numpy"
```

**Expected packages:**
- opencv-python (>= 4.8.0)
- mediapipe (>= 0.10.14)
- tensorflow (>= 2.13.0)
- scikit-learn (>= 1.3.0)
- pandas (>= 2.0.0)
- numpy (>= 1.24.0)

---

## ✅ FINAL SUBMISSION CHECKLIST

Go through this checklist before submitting:

### Code & Implementation
- [ ] All 4 models implemented (RF, SVM, NN, CNN)
- [ ] All 3 features working (EAR, MAR, Head Pose)
- [ ] Head pose returns non-zero values (pitch, yaw, roll)
- [ ] Real-time detection works with all 4 models
- [ ] No syntax errors in any Python files
- [ ] All imports work correctly

### Training & Models
- [ ] Models trained successfully
- [ ] All model files exist (4 models + scalers)
- [ ] Confusion matrices generated for all models
- [ ] Model comparison chart exists
- [ ] All accuracies > 85%
- [ ] Best model > 95% accuracy

### Testing & Validation
- [ ] Unit tests pass (pytest)
- [ ] Feature extraction tested
- [ ] Real-time detection tested with each model
- [ ] Webcam detection works
- [ ] Alert system works (audio + visual)
- [ ] Can toggle landmarks (press 's')
- [ ] Can quit cleanly (press 'q')

### Documentation
- [ ] README.md present
- [ ] IMPLEMENTATION_COMPLETE.txt present
- [ ] QUICK_START.md present
- [ ] TESTING_GUIDE.md present (this file)
- [ ] requirements.txt present with all dependencies
- [ ] Comments in code are clear

### Deliverables
- [ ] Source code complete
- [ ] Trained models saved
- [ ] Confusion matrices (PNG files)
- [ ] Model comparison visualization
- [ ] Documentation complete
- [ ] Demo script works

### Presentation Ready
- [ ] Can demonstrate real-time detection
- [ ] Can explain each model
- [ ] Can show performance comparison
- [ ] Can show confusion matrices
- [ ] Can explain feature extraction

---

## 🎓 SUBMISSION PACKAGE

Your final submission should include:

```
drowsiness-detection/
├── src/                     # All source code
├── models/                  # All trained models + visualizations
├── notebooks/               # Jupyter notebooks (optional)
├── tests/                   # Unit tests
├── data/features/           # Extracted features (CSV)
├── requirements.txt         # Dependencies
├── README.md                # Project overview
├── IMPLEMENTATION_COMPLETE.txt   # Technical docs
├── QUICK_START.md           # Quick start guide
├── TESTING_GUIDE.md         # This file
└── demo.py                  # Demo script
```

**Optional to include:**
- `data/raw/` - Usually too large, mention it's downloadable
- Training logs - If requested
- Jupyter notebook outputs - If executed

---

## 🚨 Common Issues & Solutions

### Issue 1: TensorFlow ImportError
**Solution:**
```bash
pip uninstall tensorflow keras
pip install tensorflow==2.13.0 keras==2.13.0
```

### Issue 2: Webcam not detected
**Solution:**
- Check camera permissions in OS settings
- Try changing camera index: `cv2.VideoCapture(1)` instead of `0`
- Test camera with: `python demo.py`

### Issue 3: Head pose still returning zeros
**Solution:**
- The fix should work. If still zero, check:
```bash
python -c "
import sys
sys.path.insert(0, 'src')
from features.head_pose import HeadPoseEstimator
import numpy as np

estimator = HeadPoseEstimator(640, 480)
# Create valid landmarks
landmarks = np.array([[i*10, i*5] for i in range(468)], dtype=np.float32)
pitch, yaw, roll = estimator.get_pose(landmarks)
print(f'Pitch: {pitch}, Yaw: {yaw}, Roll: {roll}')
print('Should NOT all be 0.0!')
"
```

### Issue 4: Models not loading
**Solution:**
- Verify model files exist: `ls -lh models/*/`
- Retrain if needed: `python src/models/train_all_models.py`

### Issue 5: Low accuracy
**Solution:**
- Check class imbalance in data
- Verify features are extracted correctly
- Try different hyperparameters
- Collect more training data

---

## 📊 Expected Results Summary

| Test | Expected Result | Pass/Fail |
|------|----------------|-----------|
| Environment Setup | All imports work | [ ] |
| Feature Extraction | EAR, MAR, Head Pose non-zero | [ ] |
| Unit Tests | 3/3 tests pass | [ ] |
| Model Training | All 4 models train | [ ] |
| Model Accuracy | RF: >95%, Others: >85% | [ ] |
| Real-time RF | Detects drowsiness | [ ] |
| Real-time SVM | Detects drowsiness | [ ] |
| Real-time NN | Detects drowsiness | [ ] |
| Real-time CNN | Detects drowsiness | [ ] |
| Demo Script | Works with webcam | [ ] |
| Head Pose | Non-zero values | [ ] |
| Alert System | Audio + visual alerts | [ ] |

---

## 🎉 YOU'RE READY TO SUBMIT IF:

✅ All checkboxes above are checked
✅ All 4 models trained successfully
✅ Real-time detection works with all models
✅ Head pose returns non-zero values
✅ Documentation is complete
✅ You can demonstrate the system live

**Congratulations! Your project is complete and ready for submission!** 🚗💤🔔

---

## 📞 Need Help?

If something doesn't work:
1. Check error messages carefully
2. Verify all files exist
3. Check `IMPLEMENTATION_COMPLETE.txt` for detailed docs
4. Ensure virtual environment is activated
5. Verify all dependencies installed correctly

Good luck with your submission! 🎓
