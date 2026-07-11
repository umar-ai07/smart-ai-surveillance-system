import cv2
import numpy as np
from ultralytics import YOLO

# Load model
model = YOLO('models/weapon_detect.pt')

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.5

# Weapon classes
WEAPON_CLASSES = {43: 'knife'}

# Colors
ALERT_COLOR = (0, 0, 255)
SAFE_COLOR = (0, 255, 0)

def detect_weapons(frame):
    """Detect weapons in a single frame — used by dashboard"""
    results = model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)
    weapon_detected = False
    detected_weapons = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if class_id in WEAPON_CLASSES:
            weapon_detected = True
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = WEAPON_CLASSES[class_id]
            detected_weapons.append((label, confidence))

            cv2.rectangle(frame, (x1, y1), (x2, y2), ALERT_COLOR, 2)
            label_text = f"{label}: {confidence:.2f}"
            (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), ALERT_COLOR, -1)
            cv2.putText(frame, label_text, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return frame, weapon_detected, detected_weapons

def run_weapon_detection():
    """Run standalone weapon detection with webcam"""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam not found!")
        return

    print("Weapon Detection System is running... Press 'q' to quit")
    print("-" * 40)

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame!")
            break

        frame_count += 1
        frame, weapon_detected, detected_weapons = detect_weapons(frame)

        if weapon_detected:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 60), ALERT_COLOR, -1)
            cv2.putText(frame, "WARNING: WEAPON DETECTED!", (10, 42),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        else:
            cv2.putText(frame, "Status: CLEAR", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, SAFE_COLOR, 2)

        cv2.imshow('Smart Surveillance - Weapon Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_weapon_detection()