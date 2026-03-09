# 🎯 Real-Time Object Detection & Tracking

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=for-the-badge)
![SORT](https://img.shields.io/badge/Tracker-SORT-red?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

**A real-time object detection and tracking system powered by YOLOv8 and SORT algorithm.**  
Detects 80+ object classes from webcam or video files, with persistent tracking IDs across frames.

</div>

---

## 📸 What It Does

- 🎥 **Live video input** from webcam or any video file
- 🔍 **Detects 80+ objects** using YOLOv8 (people, cars, animals, everyday items)
- 🏷️ **Labels each object** with class name and confidence score
- 🔢 **Assigns persistent IDs** that follow objects across frames
- 📦 **Colored bounding boxes** per unique tracked object
- 📊 **Live object count** displayed on screen

---

## 🧠 How It Works

```
Webcam / Video File
        ↓
   OpenCV Frame Capture
        ↓
   YOLOv8 Detection  ──→  Bounding Boxes + Class Labels
        ↓
   SORT Tracker  ──→  Kalman Filter + Hungarian Algorithm
        ↓
   Persistent IDs Assigned to Each Object
        ↓
   Annotated Live Output Window
```

---

## 🗂️ Project Structure

```
object-tracking/
│
├── main.py              # Main script — detection + tracking pipeline
├── sort_tracker.py      # SORT algorithm implementation (Kalman Filter)
├── .gitignore           # Ignores venv, model weights, cache
├── README.md            # You're reading this!
│
└── venv/                # Virtual environment (not pushed to GitHub)
```

---

## ⚙️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Video I/O | OpenCV | Capture frames, draw annotations |
| Detection | YOLOv8 (Ultralytics) | Identify objects per frame |
| Tracking | SORT Algorithm | Assign persistent IDs across frames |
| Motion Prediction | Kalman Filter | Predict object position between frames |
| Assignment | Hungarian Algorithm | Match detections to existing tracks |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YourUsername/object-detection-tracking.git
cd object-detection-tracking
```

### 2. Create & Activate Virtual Environment
```bash
python -m venv venv

# Windows
.\venv\Scripts\Activate.ps1

# Mac / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install opencv-python ultralytics numpy filterpy scipy
```

### 4. Run the Project
```bash
python main.py
```

> ⚡ On first run, YOLOv8 will automatically download the model weights (~6MB). Then your webcam will open with live detection and tracking!

---

## 🎛️ Configuration

Inside `main.py`, you can customize these settings:

```python
SOURCE = 0              # 0 = webcam | "video.mp4" = video file
CONFIDENCE = 0.4        # Detection threshold (0.0 - 1.0)
TARGET_CLASSES = None   # None = all | [0, 2] = person + car only
```

### Common Object Class IDs (COCO Dataset)

| ID | Object | ID | Object |
|----|--------|----|--------|
| 0  | person | 15 | cat    |
| 2  | car    | 16 | dog    |
| 3  | motorcycle | 24 | backpack |
| 5  | bus    | 39 | bottle |
| 7  | truck  | 63 | laptop |

---

## 📦 Model Options

Swap models by changing one line in `main.py`:

```python
model = YOLO("yolov8n.pt")   # Nano   — fastest, less accurate
model = YOLO("yolov8s.pt")   # Small  — balanced
model = YOLO("yolov8m.pt")   # Medium — more accurate
model = YOLO("yolov8l.pt")   # Large  — most accurate, slowest
```

---

## 🖥️ Output Preview

```
┌─────────────────────────────────────────┐
│  Objects: 3                             │
│                                         │
│  ┌──────────────────┐                   │
│  │ ID:1 person 0.91 │                   │
│  │                  │                   │
│  └──────────────────┘                   │
│                    ┌───────────────┐    │
│                    │ ID:2 car 0.87 │    │
│                    └───────────────┘    │
└─────────────────────────────────────────┘
               Press Q to quit
```

---

## 🔧 Troubleshooting

| Problem | Fix |
|--------|-----|
| `No module named cv2` | Activate venv, then `pip install opencv-python` |
| Webcam won't open | Try `SOURCE = 1` instead of `0` |
| Slow performance | Use `yolov8n.pt` (nano model) |
| PowerShell won't activate venv | Run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| Black window closes instantly | Check your video file path is correct |

---

## 🌍 Real-World Applications

This project is the foundation of many real-world systems:

- 🏪 **Retail Analytics** — Count customers entering/exiting stores
- 🚗 **Traffic Monitoring** — Track and count vehicles at intersections
- 🔒 **Security Systems** — Detect and follow intruders in CCTV footage
- 🏋️ **Fitness Apps** — Track body movement and posture in real time
- 🏟️ **Sports Analytics** — Follow players and ball movement on field
- 🤖 **Robotics** — Give robots real-time visual awareness

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

<div align="center">

Made with ❤️ using Python, YOLOv8, and OpenCV

⭐ **Star this repo if you found it useful!** ⭐

</div>
