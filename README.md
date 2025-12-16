# Driver Drowsiness Detection System

A real-time driver drowsiness detection system using computer vision and machine learning techniques.

## 👥 Team Structure

This project is divided among 3 team members:

- **Person 1**: Data Processing & Feature Extraction (EAR, MAR, Head Pose)
- **Person 2**: Traditional ML Models (Random Forest, SVM, Neural Network)
- **Person 3**: Deep Learning (CNN) & Real-time Detection System

## 📁 Project Structure

```
drowsiness-detection/
├── data/
│   ├── raw/                    # Original downloaded datasets
│   ├── processed/              # Preprocessed data
│   └── features/               # Extracted features (CSV/numpy)
├── models/                     # Trained models (Person 2 & 3)
├── src/
│   ├── data_processing/        # Data download & preprocessing
│   ├── features/               # Feature extraction (EAR, MAR, Head Pose)
│   └── utils/                  # Utility functions
├── notebooks/                  # Jupyter notebooks for analysis
├── tests/                      # Unit tests
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Getting Started (Person 1)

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

### Step 4: Data Exploration

Open the Jupyter notebook:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

### Step 5: Feature Extraction

Run feature extraction:

```bash
python src/features/extract_features.py
```

This will generate feature files in `data/features/` for Person 2 to use.

## 📊 Person 1 Deliverables

- [ ] Processed datasets in `data/processed/`
- [ ] Feature files (CSV/numpy) in `data/features/`
- [ ] Jupyter notebooks for EDA and feature analysis
- [ ] Feature extraction modules (face_detector.py, eye_aspect_ratio.py, etc.)
- [ ] Documentation of thresholds and parameters

## 🔧 Key Features to Extract

1. **Eye Aspect Ratio (EAR)**: Measures eye openness
2. **Mouth Aspect Ratio (MAR)**: Detects yawning
3. **Head Pose**: Pitch, yaw, roll angles

## 📚 Resources

- [MediaPipe Face Mesh Documentation](https://google.github.io/mediapipe/solutions/face_mesh.html)
- [Eye Aspect Ratio Paper](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)
- [Kaggle Datasets](https://www.kaggle.com/datasets)

## 🤝 Contributing

Each team member should work on their designated branch and create pull requests for integration.

## 📝 License

This project is for educational purposes (IN402 - ML Course).
