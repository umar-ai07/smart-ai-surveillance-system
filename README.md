# Smart AI Surveillance & Threat Detection System

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Custom_Trained-purple?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square&logo=streamlit)
![Flask](https://img.shields.io/badge/Flask-REST_API-black?style=flat-square&logo=flask)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?style=flat-square&logo=docker)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-green?style=flat-square&logo=opencv)

A real-time AI surveillance system that autonomously monitors video feeds, detects threats, tracks persons, recognizes faces, and sends instant alerts — built as a production-level portfolio project.


## What This System Does

Most CCTV systems just record footage. This system thinks. It watches the camera feed in real time and can:

- Detect persons, weapons (guns, knives), fire, smoke, and mask violations simultaneously
- Track each person with a unique ID across frames using DeepSORT
- Recognize known faces and flag unknown ones
- Send email and sound alerts the moment a threat is detected
- Save every detection to a database with a snapshot
- Generate downloadable PDF incident reports
- Serve all data through a secured REST API

Everything runs on a single live Streamlit dashboard with toggleable detectors, confidence controls, and a real-time crowd heatmap.


## Core Modules

**Detection**
- Person Detection — YOLOv8, real-time person count
- Weapon Detection — custom trained on 772 weapon images (pistol, rifle, knife)
- Fire & Smoke Detection — custom trained on 1700+ images + HSV color backup
- Mask Detection — 3-class (with mask / no mask / incorrect mask)

**Tracking & Recognition**
- DeepSORT — Kalman filtering + deep appearance descriptors, unique IDs per person
- Face Recognition — dlib 128-dimensional encodings, cosine distance matching

**Alerts**
- Email via SMTP (Gmail supported) with snapshot attachment
- Sound alarm with per-threat frequency and cooldown system

**Data & Reporting**
- SQLite database — all detections, alerts, face logs with timestamps
- Auto-saved snapshots on every threat
- PDF report generation for any time range

**API**
- Flask REST API with API key authentication and rate limiting
- Endpoints: /status, /detections, /snapshot/<id>, /alert

**Deployment**
- Full Dockerfile and docker-compose for containerized cloud deployment


## Tech Stack

| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv8 (Ultralytics) |
| Object Tracking | DeepSORT |
| Face Recognition | face_recognition (dlib) |
| Video Processing | OpenCV 4.8 |
| Dashboard | Streamlit 1.28 |
| Backend API | Flask 3.0 |
| Database | SQLite |
| PDF Reports | ReportLab |
| Containerization | Docker + docker-compose |
| Language | Python 3.10+ |


## Project Structure

```
surveillance-system/
├── models/
│   ├── person_detect.pt        # YOLOv8 person model
│   ├── weapon_detect.pt        # Custom trained — 772 images
│   ├── fire_smoke.pt           # Custom trained — 1700+ images
│   └── mask_detect.pt          # Custom trained mask model
├── detectors/
│   ├── person_detector.py
│   ├── weapon_detector.py
│   ├── fire_detector.py
│   └── mask_detector.py
├── tracker/
│   └── deep_sort_tracker.py
├── face_recognition_module/
│   ├── known_faces/
│   └── face_recognizer.py
├── alerts/
│   ├── email_alert.py
│   └── sound_alert.py
├── dashboard/
│   └── app.py
├── api/
│   └── server.py
├── database/
│   ├── db_manager.py
│   └── surveillance.db
├── reports/
│   └── report_generator.py
├── utils/
│   └── helpers.py
├── data/
├── snapshots/
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```


## Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/surveillance-system.git
cd surveillance-system

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard/app.py

# Run API (separate terminal)
python api/server.py
```


## Docker

```bash
docker-compose up --build

# Dashboard → http://localhost:8501
# API       → http://localhost:5000
```


## REST API

Base URL: `http://localhost:5000`
Auth: `X-API-Key: surveillance_api_key_2026`

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /status | System health and uptime |
| GET | /detections | Recent detections |
| GET | /snapshot/<id> | Saved snapshot image |
| POST | /alert | Trigger manual alert |


## Face Recognition Setup

Add photos to `face_recognition_module/known_faces/`:

```
known_faces/
├── umar.jpg
├── ahmed.jpg
```

System automatically encodes and recognizes these faces in real time.


## Performance

| Metric | Value |
|--------|-------|
| Speed (GPU) | 15-30 FPS |
| Speed (CPU) | 5-10 FPS |
| Weapon mAP | > 0.75 |
| Alert Latency | < 2 seconds |
| DB Write | < 100ms |


## Future Work

- Multi-camera support
- License plate recognition
- Emotion detection
- Mobile push notifications
- Edge deployment on Raspberry Pi / Jetson Nano
- React dashboard with WebSocket streaming