# FaceRocogoVoice – Face Recognition with Voice Greeting System

## Overview

FaceRocogoVoice is a real-time Face Recognition and Voice Greeting System developed using Python, OpenCV, and Text-to-Speech technology. The project captures facial images, trains a face recognition model using the LBPH (Local Binary Pattern Histogram) algorithm, and identifies individuals through a webcam in real time. Once a known face is recognized, the system greets the person using voice output.

The project combines Computer Vision and Speech Synthesis to create an interactive and intelligent face recognition application suitable for authentication, attendance systems, and smart access control solutions.

---

## Features

- Real-time face detection using Haar Cascade Classifier
- Face dataset creation through webcam
- Automatic face image capture and storage
- Face recognition using LBPH algorithm
- Voice greeting using Text-to-Speech (pyttsx3)
- Unknown face detection
- Training accuracy calculation
- Real-time testing accuracy display
- Multi-user support using ID and Name mapping
- Lightweight and efficient implementation

---

## Technologies Used

- Python
- OpenCV
- NumPy
- pyttsx3
- JSON
- Haar Cascade Classifier
- LBPH Face Recognizer

---

## Project Workflow

### 1. Face Data Collection

The system captures face images through a webcam and stores them in the dataset folder.

For every user:

- Enter User ID
- Enter User Name
- Capture 40 face images automatically
- Images are saved in grayscale format

Example:

```text
User.1.1.jpg
User.1.2.jpg
User.1.3.jpg
...
User.1.40.jpg
```

---

### 2. Dataset Storage

All captured face images are stored inside the dataset folder.

```text
dataset/
├── User.1.1.jpg
├── User.1.2.jpg
├── User.22.1.jpg
├── User.22.2.jpg
└── ...
```

The system also stores user information inside:

```text
names.json
```

Example:

```json
{
    "1": "Chandra Sekhar",
    "22": "John"
}
```

---

### 3. Face Model Training

The training module:

- Reads all face images
- Extracts user IDs
- Trains the LBPH Face Recognizer
- Saves the trained model

Generated file:

```text
trainer.yml
```

The system also calculates training accuracy after training completion.

---

### 4. Real-Time Face Recognition

The recognition module:

- Opens webcam
- Detects faces using Haar Cascade
- Identifies users using the trained LBPH model
- Displays recognized names
- Rejects unknown faces
- Calculates testing accuracy

---

### 5. Voice Greeting System

When a known face is recognized, the system automatically greets the user.

Example:

```text
Hello Chandra Sekhar
```

Voice output is generated using:

```python
pyttsx3
```

To avoid repeated greetings, the system waits 3 seconds before greeting the same person again.

---

## Project Structure

```text
FaceRocogoVoice/
│
├── creator.py
├── TrainingAccurency.py
├── TestingAccRecog.py
├── names.json
├── trainer.yml
├── haarcascade_frontalface_default.xml
│
├── dataset/
│   ├── User.1.1.jpg
│   ├── User.1.2.jpg
│   ├── ...
│
├── .vscode/
│
└── README.md
```

---

## How It Works

### Face Detection

The project uses OpenCV's Haar Cascade Classifier to detect human faces from webcam frames. Haar Cascades are widely used for fast real-time face detection. :contentReference[oaicite:0]{index=0}

### Face Recognition

The project uses the LBPH (Local Binary Pattern Histogram) Face Recognizer available in OpenCV. LBPH is computationally efficient and commonly used for face recognition tasks. :contentReference[oaicite:1]{index=1}

### Voice Output

The pyttsx3 library converts text into speech and greets recognized users through the system speaker.

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Chandrasekhar152/FaceRocogoVoice.git
```

### Navigate to Project Folder

```bash
cd FaceRocogoVoice
```

### Install Required Libraries

```bash
pip install opencv-python
pip install opencv-contrib-python
pip install numpy
pip install pyttsx3
```

Or install all at once:

```bash
pip install opencv-python opencv-contrib-python numpy pyttsx3
```

---

## Usage

### Step 1: Capture Face Images

Run:

```bash
python creator.py
```

Enter:

```text
User ID
User Name
```

The system will automatically capture 40 facial images.

---

### Step 2: Train the Model

Run:

```bash
python TrainingAccurency.py
```

Output:

```text
Model trained successfully
Training Accuracy: XX%
```

---

### Step 3: Start Face Recognition

Run:

```bash
python TestingAccRecog.py
```

The webcam will start and recognize trained users in real time.

---

## Sample Output

### Recognized Face

```text
Chandra Sekhar (34.5)
Hello Chandra Sekhar
```

### Unknown Face

```text
Unknown (78.2)
```

### Training Result

```text
Model trained successfully
Training Accuracy: 100%
```

### Testing Result

```text
Overall Testing Accuracy: XX%
```

---

## Applications

- Smart Attendance Systems
- Face-Based Authentication
- Office Entry Management
- Student Attendance Tracking
- Visitor Identification Systems
- Smart Home Access Control
- Security Monitoring Systems

---

## Future Enhancements

- Deep Learning Based Face Recognition
- Face Mask Detection
- Multiple Face Tracking
- Attendance Report Generation
- Database Integration
- Cloud Deployment
- GUI Dashboard
- Email Notification System
- Mobile Application Support

---

## Learning Outcomes

Through this project, the following concepts are implemented:

- Computer Vision
- Face Detection
- Face Recognition
- OpenCV
- Haar Cascade Classifier
- LBPH Algorithm
- Dataset Creation
- Model Training
- Real-Time Prediction
- Speech Synthesis
- Python Automation

---

## Results

The system successfully captures face images, trains an LBPH face recognition model, identifies known users in real time, rejects unknown faces, and generates personalized voice greetings. The combination of OpenCV and pyttsx3 creates an interactive and practical face recognition application.

---

## Author

**Chandrasekhar Sadhu**

GitHub Repository:

https://github.com/Chandrasekhar152/FaceRocogoVoice

GitHub Profile:

https://github.com/Chandrasekhar152

---

## License

This project is developed for educational, learning, and research purposes. Feel free to use and modify it for academic and personal projects.
