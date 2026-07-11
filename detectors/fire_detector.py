import cv2
import numpy as np
from ultralytics import YOLO

# Load model
model = YOLO('models/fire_smoke.pt')

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.5

# Colors
FIRE_COLOR = (0, 69, 255)     # Orange-Red for fire
SMOKE_COLOR = (128, 128, 128)  # Gray for smoke
ALERT_COLOR = (0, 0, 255)      # Red for alert

def detect_fire_color(frame):
    """Detect fire using color analysis as backup method"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_fire = np.array([0, 100, 100])
    upper_fire = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower_fire, upper_fire)
    fire_pixels = cv2.countNonZero(mask)
    total_pixels = frame.shape[0] * frame.shape[1]
    fire_ratio = fire_pixels / total_pixels
    return fire_ratio > 0.02, fire_ratio, mask

def detect_fire(frame):
    """Detect fire/smoke in a single frame — used by dashboard"""
    fire_detected = False
    smoke_detected = False
    fire_ratio = 0.0

    # Method 1: YOLOv8 model detection
    try:
        results = model(frame, verbose=False)
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id].lower()

            if confidence > CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if 'fire' in class_name:
                    fire_detected = True
                    color = FIRE_COLOR
                elif 'smoke' in class_name:
                    smoke_detected = True
                    color = SMOKE_COLOR
                else:
                    continue

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name}: {confidence:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    except:
        pass

    # Method 2: Color based fire detection (backup)
    color_fire, fire_ratio, fire_mask = detect_fire_color(frame)
    if color_fire:
        fire_detected = True
        fire_overlay_colored = np.zeros_like(frame)
        fire_overlay_colored[:, :, 2] = fire_mask
        frame = cv2.addWeighted(frame, 0.8, fire_overlay_colored, 0.2, 0)

    return frame, fire_detected, smoke_detected, fire_ratio

def draw_alert_banner(frame, text, color):
    """Draw full width alert banner"""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 60), color, -1)
    cv2.putText(frame, text, (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return frame

def run_fire_detection():
    """Run standalone fire detection with webcam"""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam not found!")
        return

    print("Fire & Smoke Detection System is running...")
    print("Press 'q' to quit")
    print("-" * 40)

    frame_count = 0
    fire_alert_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame!")
            break

        frame_count += 1
        frame, fire_detected, smoke_detected, fire_ratio = detect_fire(frame)

        if fire_detected:
            fire_alert_count += 1
            frame = draw_alert_banner(frame, "EMERGENCY: FIRE DETECTED!", FIRE_COLOR)
            print(f"[EMERGENCY] Frame {frame_count}: Fire detected!")
        elif smoke_detected:
            frame = draw_alert_banner(frame, "WARNING: SMOKE DETECTED!", SMOKE_COLOR)
            print(f"[WARNING] Frame {frame_count}: Smoke detected!")
        else:
            cv2.putText(frame, "Status: CLEAR", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, f"Frame: {frame_count} | Fire Ratio: {fire_ratio:.3f}",
                   (10, frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Smart Surveillance - Fire & Smoke Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("-" * 40)
    print(f"Total frames: {frame_count}")
    print(f"Fire alerts: {fire_alert_count}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_fire_detection()