---
title: Driver Drowsiness Detection
emoji: 😴
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
---

# Driver Drowsiness Detection System

![Python](https://img.shields.io/badge/Python-3.x-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![Status](https://img.shields.io/badge/Project-Academic-orange)

## Overview

This project is a real-time **Driver Drowsiness Detection System** built using Computer Vision and Machine Learning techniques.
The system monitors a driver's eyes through a webcam feed and detects signs of fatigue or sleepiness. When prolonged eye closure is detected, an alert alarm is triggered to help prevent accidents caused by drowsy driving.

The goal of this project is to demonstrate a practical application of AI in road safety using real-time video processing.

This project was developed as part of a university group project focusing on real-time AI applications.

---

## Demo

*(Demo GIF or screenshots will be added soon.)*

### Example Workflow

The system operates in real time using the following logic:

* **Eyes Open →** Driver is detected as alert (normal state).
* **Eyes Closed for consecutive frames →** Drowsiness condition detected.
* **Drowsiness detected →** Audible alarm is automatically activated to alert the driver.

---

## How It Works

The system follows this pipeline:

1. Capture live video from webcam
2. Detect face region using OpenCV
3. Extract eye regions from detected face
4. Use a trained ML model to classify eye state (Open / Closed)
5. Track consecutive frames with closed eyes
6. Trigger an alarm when drowsiness threshold is exceeded

---

## Design Decisions & Challenges

### Design Decisions

* Chose real-time webcam processing to simulate a practical driver monitoring system.
* Used computer vision techniques with a machine learning model to balance accuracy and performance.
* Implemented frame-based detection logic to reduce false alarms caused by blinking.

### Challenges Faced

* Maintaining real-time performance while processing video frames continuously.
* Handling variations in lighting conditions and face positioning.
* Reducing false positives caused by normal blinking behavior.

### Solutions

* Introduced a consecutive-frame threshold before triggering alerts.
* Optimized frame processing to maintain smooth detection.
* Tested the system under different conditions to improve reliability.

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Machine Learning Model
* Real-time Video Processing

---

## Project Structure

```
drowsiness-detection/
│
├── src/
│   └── detection/
│       ├── realtime_detector.py   # Main entry point for real-time detection
│       ├── utils/                 # Helper functions for processing and inference
│       └── models/                # Pre-trained ML models (rf, cnn, svm, nn)
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/yagha52/drowsiness-detection.git
cd drowsiness-detection
```

---

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

---

### 3. Activate the Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

---

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 5. Run the Real-Time Detector

```bash
cd src/detection
python realtime_detector.py --model rf
```

#### Available Models

You can choose which model to run:

* `rf` → Random Forest (**default**)
* `cnn` → Convolutional Neural Network
* `svm` → Support Vector Machine
* `nn` → Neural Network

Example:

```bash
python realtime_detector.py --model cnn
```

---

## Results

* Real-time detection using webcam input
* Automatic alert when eyes remain closed for a defined duration
* Demonstrates a practical fatigue monitoring application

---

## Limitations

* Performance depends on lighting conditions
* Accuracy may decrease when face is partially occluded
* Designed for single-user detection

---

## Future Improvements

* Web-based interface using Flask
* Mobile or edge-device deployment
* Improved model accuracy
* Multi-face detection support
* Night-time detection optimization

---

## Team

This project was developed as a university group project by:

* Yara Eslim
* Gaelle Bitar
* Lynn Youssef

## License
This project is for educational purposes.
