# Driver Drowsiness Detection System

A real-time driver drowsiness detection system using computer vision and machine learning.

**Status**: ✅ Production Ready | **Accuracy**: 98.76% | **Platform**: Cross-platform (Windows, macOS, Linux)

## 👥 Team Structure

This project is divided among 3 team members:

- **Person 1**: Data Processing & Feature Extraction (EAR, MAR) ✅ Complete
- **Person 2**: Traditional ML Models (Random Forest) ✅ Complete
- **Person 3**: Real-time Detection System ✅ Complete

## 📁 Project Structure

```
drowsiness-detection/
├── data/
│   ├── raw/                    # Original downloaded datasets (~2.8GB)
│   ├── processed/              # Preprocessed data
│   └── features/               # Extracted features (CSV/numpy)
├── models/
│   └── random_forest/
│       ├── rf_model_optimized.pkl    # Trained RF model (98.76% accuracy)
│       └── random_forest_opt_cm.png  # Confusion matrix
├── src/
│   ├── data_processing/        # Data download script
│   ├── features/               # Feature extraction (EAR, MAR)
│   ├── detection/              # Real-time detection system
│   └── utils/                  # Configuration and utilities
├── notebooks/                  # Jupyter notebooks (3 total)
│   ├── 00_quick_start.ipynb
│   ├── 01_data_and_features.ipynb
│   └── 04_model_training.ipynb
├── tests/                      # Unit tests
├── requirements.txt            # Python dependencies
├── CHANGES.txt                 # Detailed changelog
└── README.md                   # This file
```

## 🚀 Quick Start (Using Pre-trained Model)

### Step 1: Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Or activate (Linux/Mac)
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### Step 2: Run Real-time Detection

```bash
python src/detection/realtime_detector.py
```

**Controls:**
- Press `q` to quit
- Press `s` to toggle landmark overlay

The system will:
- Open your webcam
- Detect your face and extract features (EAR, MAR)
- Predict drowsiness in real-time
- Alert you with visual and audio warnings if drowsy

---

## 📖 Full Setup (From Scratch)

### Step 1: Environment Setup

1. **Create Virtual Environment**:

   ```bash
   python -m venv venv
   ```

2. **Activate Virtual Environment**:
   - Windows:

     ```bash
     venv\Scripts\activate
     ```

   - Linux/Mac:

     ```bash
     source venv/bin/activate
     ```

3. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

### Step 2: Kaggle API Setup

1. **Create Kaggle Account**: Go to [kaggle.com](https://www.kaggle.com) and sign up

2. **Get API Token**:
   - Go to [kaggle.com/account](https://www.kaggle.com/account)
   - Scroll to "API" section
   - Click "Create New API Token"
   - This downloads `kaggle.json`

3. **Place API Token**:
   - Windows: `C:\Users\YourUsername\.kaggle\kaggle.json`
   - Linux/Mac: `~/.kaggle/kaggle.json`

4. **Verify Setup**:

   ```bash
   kaggle --version
   ```

### Step 3: Download Datasets

Run the dataset download script:

```bash
python src/data_processing/download_data.py
```

This will download:

- MRL Eye Dataset (~2GB)
- Driver Drowsiness Dataset (~500MB)
- Yawn Dataset (~300MB)

### Step 4: Explore Data

```bash
jupyter notebook notebooks/01_data_and_features.ipynb
```

### Step 5: Extract Features

```bash
python src/features/extract_features.py
```

This generates:
- `data/features/extracted_features.csv` - Feature data
- `data/features/features.npy` - NumPy array
- `data/features/labels.npy` - Labels

### Step 6: Train Model (Optional)

The pre-trained model is already included, but you can retrain:

```bash
jupyter notebook notebooks/04_model_training.ipynb
```

### Step 7: Run Real-time Detection

```bash
python src/detection/realtime_detector.py
```

## 📊 Deliverables Status

### Person 1: Feature Extraction ✅
- [x] Feature extraction modules (face_detector.py, eye_aspect_ratio.py, mouth_aspect_ratio.py)
- [x] Feature files ready (CSV/numpy format in `data/features/`)
- [x] Jupyter notebooks (Quick Start + Data Analysis + Model Training)
- [x] Unit tests for EAR and MAR calculations
- [x] Configuration system with documented thresholds

### Person 2: Machine Learning ✅
- [x] Random Forest model trained (98.76% accuracy)
- [x] Model saved and ready for deployment
- [x] Confusion matrices generated
- [x] Model evaluation complete

### Person 3: Real-time System ✅
- [x] Real-time detection with webcam
- [x] Model integration (optimized RF)
- [x] Cross-platform audio/visual alerts
- [x] Feature visualization overlay
- [x] Smooth prediction with frame buffering

## 🔧 Key Features

1. **Eye Aspect Ratio (EAR)**: Measures eye openness (threshold: 0.28)
2. **Mouth Aspect Ratio (MAR)**: Detects yawning (threshold: 0.80)
3. **468-point Face Mesh**: Powered by MediaPipe
4. **Real-time Detection**: 30+ FPS on standard webcam
5. **Cross-platform Alerts**: Audio + visual alerts on all platforms

## 📚 Resources

- [MediaPipe Face Mesh Documentation](https://google.github.io/mediapipe/solutions/face_mesh.html)
- [Eye Aspect Ratio Paper](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)
- [Kaggle Datasets](https://www.kaggle.com/datasets)

## 🤝 Contributing

Each team member should work on their designated branch and create pull requests for integration.

## 📝 License

This project is for educational purposes (IN402 - ML Course).
