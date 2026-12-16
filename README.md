
# Real-Time Object Detection Using YOLO with Voice Assistant for Navigation for Visually Impaired

## About the Project

This project aims to develop a real-time object detection and voice assistance system to help visually impaired individuals understand their surrounding environment.

The system uses computer vision to identify nearby objects and a voice assistant to communicate relevant information to the user.

## Technologies Used

- Python 3.12
- YOLOv8 (Ultralytics)
- OpenCV
- PyTorch
- pyttsx3 (Text-to-Speech)
- SpeechRecognition (Voice Recognition)

## Current Development Status

- [x] Python environment setup
- [x] YOLO installation
- [x] OpenCV installation
- [x] YOLOv8 Nano model download
- [ ] Real-time webcam object detection
- [ ] Object position identification
- [ ] Voice announcement system
- [ ] Obstacle awareness
- [ ] Mobile integration

## Project Structure

```text
BlindAssistant/
├── models/
├── modules/
│   ├── camera.py
│   ├── detection.py
│   └── voice.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd BlindAssistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows CMD:

```cmd
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the YOLO model

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

### 6. Run the project

```bash
python main.py
```

## Hardware

- Laptop or computer
- Webcam
- Speakers or headphones

## Disclaimer

This project is an experimental assistive technology prototype.
It is not intended to replace a white cane or other established
mobility aids.
"# Real-Time-Object-Detection-using-YOLO" 
