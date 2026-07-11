import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
from datetime import datetime
import sys
import os
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectors.person_detector import detect_persons
from detectors.weapon_detector import detect_weapons
from detectors.fire_detector import detect_fire
from detectors.mask_detector import detect_mask
from face_recognition_module.face_recognizer import load_known_faces, detect_faces
from alerts.email_alert import send_email_alert
from alerts.sound_alert import play_alert_sound
from database.db_manager import init_database, save_detection, save_alert, save_snapshot

# Page config
st.set_page_config(
    page_title="Smart AI Surveillance System",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .alert-red {
        background: #ff000033;
        border: 2px solid red;
        border-radius: 10px;
        padding: 10px;
        color: red;
        font-weight: bold;
        text-align: center;
    }
    .alert-green {
        background: #00ff0033;
        border: 2px solid green;
        border-radius: 10px;
        padding: 10px;
        color: green;
        font-weight: bold;
        text-align: center;
    }
    .alert-orange {
        background: #ff880033;
        border: 2px solid orange;
        border-radius: 10px;
        padding: 10px;
        color: orange;
        font-weight: bold;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'running' not in st.session_state:
    st.session_state.running = False
if 'detection_logs' not in st.session_state:
    st.session_state.detection_logs = []
if 'person_count' not in st.session_state:
    st.session_state.person_count = 0
if 'threat_count' not in st.session_state:
    st.session_state.threat_count = 0
if 'unknown_count' not in st.session_state:
    st.session_state.unknown_count = 0
if 'known_count' not in st.session_state:
    st.session_state.known_count = 0
if 'heatmap' not in st.session_state:
    st.session_state.heatmap = np.zeros((480, 640), dtype=np.float32)
if 'frame_count' not in st.session_state:
    st.session_state.frame_count = 0

# Initialize database on startup
init_database()

# Load models
@st.cache_resource
def load_models():
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        max_iou_distance=0.7,
        max_cosine_distance=0.3,
        nn_budget=100
    )
    known_encodings, known_names = load_known_faces()
    return tracker, known_encodings, known_names

# Title
st.title("🎥 Smart AI Surveillance & Threat Detection System")
st.markdown("---")

# Sidebar
st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("---")

st.sidebar.subheader("🔧 Detector Settings")
enable_person   = st.sidebar.toggle("Person Detection",   value=True)
enable_weapon   = st.sidebar.toggle("Weapon Detection",   value=True)
enable_fire     = st.sidebar.toggle("Fire Detection",     value=True)
enable_mask     = st.sidebar.toggle("Mask Detection",     value=True)
enable_tracking = st.sidebar.toggle("DeepSORT Tracking",  value=True)
enable_face     = st.sidebar.toggle("Face Recognition",   value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("🔔 Alert Settings")
enable_sound  = st.sidebar.toggle("Sound Alerts",  value=True)
enable_email  = st.sidebar.toggle("Email Alerts",  value=False)
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.subheader("📷 Camera")
start_button = st.sidebar.button("▶ Start System",  type="primary",   use_container_width=True)
stop_button  = st.sidebar.button("⏹ Stop System",   type="secondary", use_container_width=True)

# Reset heatmap button
if st.sidebar.button("🔄 Reset Heatmap", use_container_width=True):
    st.session_state.heatmap = np.zeros((480, 640), dtype=np.float32)

    st.sidebar.markdown("---")
st.sidebar.subheader("📊 Saved Data")
if st.sidebar.button("🗄️ View Database Logs", use_container_width=True):
    from database.db_manager import get_recent_detections, get_stats
    st.markdown("---")
    st.subheader("🗄️ Database Logs")
    stats = get_stats()
    s1, s2, s3 = st.columns(3)
    s1.metric("Total Detections", stats['total_detections'])
    s2.metric("Total Alerts",     stats['total_alerts'])
    s3.metric("Face Logs",        stats['total_face_logs'])
    detections = get_recent_detections(limit=50)
    if detections:
        df = pd.DataFrame(detections)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No detections saved yet!")

# Main layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Feed")
    video_placeholder = st.empty()

with col2:
    st.subheader("📊 Live Statistics")
    m1, m2 = st.columns(2)
    with m1:
        person_metric  = st.empty()
        threat_metric  = st.empty()
    with m2:
        known_metric   = st.empty()
        unknown_metric = st.empty()

    st.markdown("---")
    st.subheader("🚨 Alert Status")
    alert_placeholder = st.empty()

    st.markdown("---")
    st.subheader("👤 Face Recognition")
    face_placeholder = st.empty()

# Heatmap + Log
st.markdown("---")
heatmap_col, log_col = st.columns([1, 1])

with heatmap_col:
    st.subheader("🌡️ Crowd Heatmap")
    heatmap_placeholder = st.empty()

with log_col:
    st.subheader("📋 Detection Log")
    log_placeholder = st.empty()

# Start/Stop
if start_button:
    st.session_state.running = True
    st.session_state.detection_logs = []
    st.session_state.heatmap = np.zeros((480, 640), dtype=np.float32)
    st.session_state.frame_count = 0

if stop_button:
    st.session_state.running = False

# Colors for tracking
np.random.seed(42)
TRACK_COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8)

def get_track_color(track_id):
    idx = int(track_id) % 100
    return (int(TRACK_COLORS[idx][0]),
            int(TRACK_COLORS[idx][1]),
            int(TRACK_COLORS[idx][2]))

# Main loop
if st.session_state.running:
    tracker, known_encodings, known_names = load_models()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("ERROR: Webcam not found!")
        st.session_state.running = False
    else:
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.error("ERROR: Failed to read frame!")
                break

            st.session_state.frame_count += 1
            frame_count = st.session_state.frame_count
            threats = []
            person_count = 0

            # Person Detection + DeepSORT Tracking
            if enable_person:
                results_frame, person_count = detect_persons(frame)
                detections_for_tracker = []

                person_model = YOLO('models/person_detect.pt')
                results = person_model(frame, classes=[0],
                                      verbose=False, conf=confidence_threshold)

                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    detections_for_tracker.append(
                        ([x1, y1, x2 - x1, y2 - y1], conf, 'person')
                    )

                if enable_tracking and detections_for_tracker:
                    tracks = tracker.update_tracks(detections_for_tracker, frame=frame)
                    for track in tracks:
                        if not track.is_confirmed():
                            continue
                        track_id = track.track_id
                        x1, y1, x2, y2 = map(int, track.to_ltrb())
                        color = get_track_color(track_id)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"#{track_id}",
                                   (x1, y1 - 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                   (255, 255, 255), 2)

                        # Update heatmap
                        cx = min((x1 + x2) // 2, 639)
                        cy = min((y1 + y2) // 2, 479)
                        st.session_state.heatmap[cy, cx] += 1
                else:
                    if not enable_tracking:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Weapon Detection
            if enable_weapon:
                frame, weapon_detected, detected_weapons = detect_weapons(frame)
                if weapon_detected:
                    for label, conf in detected_weapons:
                        threats.append(('weapon', conf))

            # Fire Detection
            if enable_fire:
                frame, fire_detected, smoke_detected, fire_ratio = detect_fire(frame)
                if fire_detected:
                    threats.append(('fire', fire_ratio))
                if smoke_detected:
                    threats.append(('smoke', 0.9))

            # Mask Detection
            if enable_mask:
                frame, mask_count, no_mask_count, incorrect_count = detect_mask(frame)
                if no_mask_count > 0:
                    threats.append(('mask', 0.9))

            # Face Recognition
            unknown_count = 0
            known_count = 0
            if enable_face:
                frame, known_count, unknown_count, detected_faces = detect_faces(
                    frame, known_encodings, known_names, frame_count
                )
                if unknown_count > 0:
                    threats.append(('unknown', 0.9))

            # Update session state
            st.session_state.person_count  = person_count
            st.session_state.threat_count  = len(threats)
            st.session_state.unknown_count = unknown_count
            st.session_state.known_count   = known_count

            # Handle alerts + Database save
            for threat_type, conf in threats:
                timestamp = datetime.now().strftime("%H:%M:%S")

                # Save snapshot
                snapshot_path = save_snapshot(frame, threat_type)

                # Save to database
                save_detection(threat_type, conf, snapshot_path)
                save_alert(threat_type, f"{threat_type.upper()} detected!", "high")

                st.session_state.detection_logs.insert(0, {
                    "Time":       timestamp,
                    "Threat":     threat_type.upper(),
                    "Confidence": f"{conf:.2f}",
                    "Snapshot":   snapshot_path
                })

                if enable_sound:
                    play_alert_sound(threat_type)
                if enable_email:
                    send_email_alert(threat_type, conf, snapshot_path)

            # Keep logs to 50
            st.session_state.detection_logs = st.session_state.detection_logs[:50]

            # Update UI
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

            # Metrics
            person_metric.metric("👥 Persons",  st.session_state.person_count)
            threat_metric.metric("⚠️ Threats",  st.session_state.threat_count)
            known_metric.metric("✅ Known",     st.session_state.known_count)
            unknown_metric.metric("❓ Unknown", st.session_state.unknown_count)

            # Alert status
            if threats:
                alert_placeholder.markdown(
                    f'<div class="alert-red">🚨 {threats[0][0].upper()} DETECTED!</div>',
                    unsafe_allow_html=True
                )
            else:
                alert_placeholder.markdown(
                    '<div class="alert-green">✅ ALL CLEAR</div>',
                    unsafe_allow_html=True
                )

            # Face recognition status
            if unknown_count > 0:
                face_placeholder.markdown(
                    f'<div class="alert-red">⚠️ {unknown_count} UNKNOWN PERSON(S)</div>',
                    unsafe_allow_html=True
                )
            elif known_count > 0:
                face_placeholder.markdown(
                    f'<div class="alert-green">✅ {known_count} KNOWN PERSON(S)</div>',
                    unsafe_allow_html=True
                )
            else:
                face_placeholder.markdown(
                    '<div class="alert-orange">👤 No Face Detected</div>',
                    unsafe_allow_html=True
                )

            # Heatmap update every 5 frames
            if frame_count % 5 == 0:
                heatmap_norm = cv2.normalize(
                    st.session_state.heatmap, None, 0, 255, cv2.NORM_MINMAX
                )
                heatmap_color = cv2.applyColorMap(
                    heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET
                )
                heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
                heatmap_placeholder.image(heatmap_rgb, use_column_width=True)

            # Detection log
            if st.session_state.detection_logs:
                df = pd.DataFrame(st.session_state.detection_logs)
                log_placeholder.dataframe(df, use_container_width=True)

            time.sleep(0.03)

        cap.release()

else:
    video_placeholder.info("👆 Click 'Start System' to begin surveillance")
    alert_placeholder.markdown(
        '<div class="alert-green">✅ System Ready</div>',
        unsafe_allow_html=True
    )

    from database.db_manager import get_recent_detections, get_stats

    st.markdown("---")
    st.subheader("🗄️ Saved Detection History")

    stats = get_stats()
    s1, s2, s3 = st.columns(3)
    s1.metric("Total Detections", stats['total_detections'])
    s2.metric("Total Alerts",     stats['total_alerts'])
    s3.metric("Face Logs",        stats['total_face_logs'])

    st.markdown("---")
    detections = get_recent_detections(limit=50)
    if detections:
        df = pd.DataFrame(detections)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No detections saved yet — Start system to begin!")