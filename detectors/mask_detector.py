import cv2
import numpy as np
from ultralytics import YOLO

# Load model
model = YOLO('models/mask_detect.pt')

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.5

# Colors
MASK_COLOR = (0, 255, 0)      # Green for mask
NO_MASK_COLOR = (0, 0, 255)   # Red for no mask
ALERT_COLOR = (0, 0, 255)

# Class names
MASK_CLASSES = {
    0: 'with_mask',
    1: 'without_mask',
    2: 'mask_worn_incorrectly'
}

def draw_detection(frame, x1, y1, x2, y2, label, confidence, color):
    """Draw bounding box and label"""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label_text = f"{label}: {confidence:.2f}"
    (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
    cv2.putText(frame, label_text, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame

def draw_stats(frame, mask_count, no_mask_count, incorrect_count):
    """Draw statistics panel"""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (w - 220, 0), (w, 100), (0, 0, 0), -1)
    cv2.rectangle(frame, (w - 220, 0), (w, 100), (255, 255, 255), 1)
    cv2.putText(frame, f"With Mask: {mask_count}", (w - 210, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, MASK_COLOR, 2)
    cv2.putText(frame, f"No Mask: {no_mask_count}", (w - 210, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, NO_MASK_COLOR, 2)
    cv2.putText(frame, f"Incorrect: {incorrect_count}", (w - 210, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    return frame

def detect_mask(frame):
    """Detect mask/no-mask in a single frame — used by dashboard"""
    mask_count = 0
    no_mask_count = 0
    incorrect_count = 0

    results = model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if class_id == 0:
            mask_count += 1
            color = MASK_COLOR
            label = 'With Mask'
        elif class_id == 1:
            no_mask_count += 1
            color = NO_MASK_COLOR
            label = 'No Mask'
        elif class_id == 2:
            incorrect_count += 1
            color = (0, 165, 255)
            label = 'Incorrect Mask'
        else:
            continue

        frame = draw_detection(frame, x1, y1, x2, y2, label, confidence, color)

    frame = draw_stats(frame, mask_count, no_mask_count, incorrect_count)
    return frame, mask_count, no_mask_count, incorrect_count

def run_mask_detection():
    """Run standalone mask detection with webcam"""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam not found!")
        return

    print("Mask Detection System is running...")
    print("Press 'q' to quit")
    print("-" * 40)

    frame_count = 0
    no_mask_alerts = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame!")
            break

        frame_count += 1
        frame, mask_count, no_mask_count, incorrect_count = detect_mask(frame)

        if no_mask_count > 0:
            no_mask_alerts += 1
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 60), ALERT_COLOR, -1)
            cv2.putText(frame, f"WARNING: {no_mask_count} PERSON(S) WITHOUT MASK!",
                       (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            print(f"[WARNING] Frame {frame_count}: {no_mask_count} without mask!")
        elif incorrect_count > 0:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 60), (0, 165, 255), -1)
            cv2.putText(frame, f"WARNING: {incorrect_count} INCORRECT MASK!",
                       (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Status: CLEAR - All masked", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, MASK_COLOR, 2)

        cv2.putText(frame, f"Frame: {frame_count}",
                   (10, frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Smart Surveillance - Mask Detection System', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("-" * 40)
    print(f"Total frames: {frame_count}")
    print(f"No mask alerts: {no_mask_alerts}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_mask_detection()