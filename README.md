# Smart CCTV System

An AI-powered CCTV system combining face detection, face recognition, and intelligent video compression using Python and OpenCV.

## Features

### 1. Face Recognition
- Face detection using YuNet.
- Face recognition using SFace.
- Identifies registered and unknown individuals.
- Displays recognition labels on video frames.

### 2. Intelligent Video Compression
- Analyzes consecutive video frames.
- Detects static frames using frame-difference analysis.
- Removes frames with insignificant motion.
- Generates filtered video output.
- Records removed intervals in CSV format.

### 3. Combined Smart CCTV
- Integrates face recognition and video compression.
- Processes video through a combined pipeline.
- Recognizes individuals in retained frames.
- Generates annotated CCTV footage.
- Maintains CSV logs of removed intervals.

## Technologies Used

- Python 3.12
- OpenCV
- NumPy
- YuNet
- SFace
- ONNX
- Computer Vision

## Project Structure

```text
Smart CCTV/
├── main.py
├── combined.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
├── FaceDetection/
│   ├── face.py
│   ├── known_faces/
│   ├── Input2/
│   └── face_database.pkl
└── Video Compresser/
    ├── compressor.py
    └── Input/