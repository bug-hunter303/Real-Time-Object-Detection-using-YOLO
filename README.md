# Real-Time Object Detection Using YOLO with Voice Assistant for Navigation for Visually Impaired

## About the Project

Blind Assistant is an experimental assistive technology project designed to help visually impaired individuals better understand their surrounding environment through real-time computer vision and voice feedback.

The system uses YOLO for object detection, ByteTrack for object tracking, and ZoeDepth for estimating object distances. A voice assistant communicates detected objects and their approximate positions to the user.

The long-term goal is to develop a portable, real-time navigation assistance system that can eventually be integrated with an Android smartphone camera.

## Features

- **Real-Time Object Detection:** Detects objects using YOLOv8 Nano.
- **Object Tracking:** Uses ByteTrack to maintain object identities across video frames.
- **Object Position Identification:** Determines whether an object is on the left, in front, or on the right.
- **Voice Announcements:** Announces detected objects and their positions using Windows SAPI.
- **Priority-Based Announcements:** Gives higher announcement priority to important objects, such as cell phones.
- **Distance Estimation:** Uses ZoeDepth to estimate approximate distances to detected objects.
- **Distance Smoothing:** Applies exponential smoothing to reduce sudden fluctuations in distance readings.
- **Person Filtering:** Uses bounding-box dimensions to reduce certain false person detections.
- **GPU Acceleration:** Supports NVIDIA CUDA for faster model inference when available.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| YOLOv8 (Ultralytics) | Object detection |
| ByteTrack | Object tracking |
| OpenCV | Webcam access and image processing |
| PyTorch | Deep learning framework |
| ZoeDepth | Monocular depth estimation |
| Hugging Face Transformers | Loading and running ZoeDepth |
| NumPy | Numerical operations |
| Windows SAPI / pywin32 | Text-to-speech |

## Current Development Status

### Completed / Implemented

- [x] Python environment setup
- [x] YOLOv8 installation and model loading
- [x] OpenCV webcam integration
- [x] Real-time object detection
- [x] Object position identification (left, middle, right)
- [x] ByteTrack object tracking
- [x] Persistent visible-object IDs
- [x] Voice announcement system
- [x] Priority-based voice announcement queue
- [x] Detection of multiple COCO object categories
- [x] Person detection filtering
- [x] ZoeDepth integration
- [x] Approximate object distance estimation
- [x] Distance smoothing
- [x] CUDA / GPU acceleration

### Planned Improvements

- [ ] Further improve distance estimation accuracy and stability
- [ ] Improve detection of small and partially occluded objects
- [ ] Develop obstacle awareness and collision warnings
- [ ] Improve object tracking consistency
- [ ] Introduce more intelligent navigation guidance
- [ ] Optimize performance for real-time mobile use
- [ ] Android smartphone camera integration
- [ ] Mobile application development

## Project Structure

```text
BlindAssistant/
│
├── models/
│
├── modules/
│   ├── camera.py
│   ├── detection.py
│   ├── voice.py
│   └── object_reid.py
│
├── main.py
├── main_tracking_voice.py
│
├── depth_test.py
├── depth_yolo_test.py
├── zoedepth_test.py
├── zoedepth_yolo_test.py
├── reid_test.py
├── test_positions.py
├── test_voice.py
│
├── bytetrack_blindassistant.yaml
├── yolov8n.pt
│
├── requirements.txt
├── requirements-before-gpu.txt
├── README.md
├── .gitignore
│
└── venv/
```

*Note: The project also contains experimental scripts and test files used during development. The main integrated application is `main_tracking_voice.py`.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/bug-hunter303/Real-Time-Object-Detection-using-YOLO.git
```

Navigate into the project directory:

```bash
cd Real-Time-Object-Detection-using-YOLO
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

For NVIDIA GPU acceleration, install a compatible CUDA-enabled PyTorch build for your GPU and system.

### 5. Download the YOLO model

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

The ZoeDepth model is loaded through Hugging Face Transformers and may download its weights automatically on the first run.

### 6. Run the application

Start the integrated application:

```cmd
python main_tracking_voice.py
```

Press **Q** to exit the application.

## Hardware Requirements

### Minimum Requirements

- Windows or compatible operating system
- Python 3.12
- Webcam or camera
- Speakers or headphones
- Sufficient RAM for deep learning inference

### Recommended Hardware

- NVIDIA GPU with CUDA support
- 8 GB or more system RAM
- Dedicated GPU memory for improved inference performance
- External webcam or smartphone camera for future integration

## How It Works

The system follows this general processing pipeline:

```text
Webcam Input
     |
     v
YOLO Object Detection
     |
     v
ByteTrack Object Tracking
     |
     v
Object Identification
     |
     +----------------------+
     |                      |
     v                      v
Position Identification   ZoeDepth
     |                      |
     |                      v
     |                Distance Estimation
     |                      |
     +----------+-----------+
                |
                v
       Voice Assistant
                |
                v
       Audio Announcements
```

1. The webcam captures live video frames.
2. YOLO identifies objects in the captured frames.
3. ByteTrack assigns tracking IDs to detected objects.
4. The system identifies the approximate horizontal position of each object.
5. ZoeDepth estimates scene depth, which is sampled within detected object bounding boxes.
6. The voice assistant announces relevant objects and their positions.

## Limitations

- Distance estimates are model-based approximations and may vary with lighting, camera quality, and scene conditions.
- Object detection can fail when objects are small, partially hidden, or visually similar to their surroundings.
- The current implementation uses a laptop webcam and is not yet optimized for smartphone deployment.
- The current system does not provide fully reliable collision detection or autonomous navigation.

## Future Scope

The project aims to evolve into a more complete assistive navigation system.

Potential future developments include:

- Smartphone camera integration.
- Real-time obstacle and collision awareness.
- Improved distance and spatial estimation.
- Intelligent voice-guided navigation.
- More efficient inference for mobile devices.
- Integration with wearable assistive technology.

## Disclaimer

Blind Assistant is an experimental assistive technology prototype developed for educational and research purposes.

It is not a certified mobility aid and should not replace a white cane, guide dog, orientation and mobility training, or other established safety measures. Distance estimates and voice announcements may be inaccurate or delayed.