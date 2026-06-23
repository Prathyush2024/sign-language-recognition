# Sign Language Recognition System

## Project Overview

This project is a real-time Sign Language Recognition System developed using Python, OpenCV, MediaPipe, and Machine Learning. The system captures hand gestures through a webcam, extracts hand landmark features using MediaPipe, and recognizes sign language gestures using a trained Random Forest classifier.

The objective of this project is to facilitate communication through automated sign recognition and provide a foundation for assistive technologies for individuals with hearing or speech impairments.

## Team Members

* Member 1: Prathyush
* Member 2: [Add Name]
* Member 3: [Add Name]

## Technologies Used

* Python
* OpenCV
* MediaPipe
* NumPy
* Scikit-learn
* Joblib
* Pyttsx3

## Project Structure

SIGN/

├── dataset/

├── model/

├── collect_data.py

├── train_model.py

├── predict_asl.py

├── collect.bat

├── train.bat

├── predict.bat

└── README.md

## Features

* Real-time hand gesture detection
* Custom dataset collection
* Machine learning-based gesture classification
* Live sign prediction using webcam
* Extensible architecture for adding new signs
* Speech output support (optional)

## Workflow

1. Collect gesture samples using `collect_data.py`
2. Train the model using `train_model.py`
3. Perform live prediction using `predict_asl.py`

## Installation

Install the required dependencies:

```bash
pip install opencv-python mediapipe numpy scikit-learn joblib pyttsx3
```

## Running the Project

### Step 1: Collect Data

```bash
python collect_data.py
```

Enter a label and collect 200 samples.

### Step 2: Train the Model

```bash
python train_model.py
```

This generates the trained model file:

```text
model/asl_model.pkl
```

### Step 3: Run Prediction

```bash
python predict_asl.py
```

Show a trained hand gesture in front of the webcam to obtain predictions.

## Machine Learning Model

Algorithm Used:

* Random Forest Classifier

Model Parameters:

* Number of Trees: 200
* Maximum Depth: 20

## Future Enhancements

* Streamlit-based web interface
* Sentence formation from multiple gestures
* Cloud deployment
* Mobile application integration
* Support for custom user-defined sign languages

## License

This project is developed for academic and educational purposes as part of a Final Year B.Tech Project.
