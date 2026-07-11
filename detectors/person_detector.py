import cv2
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO('models/person_detect.pt')

# Detection confidence threshold
CONFIDENCE_THRESHOLD = 0.5

def detect_persons(frame):
    """Detect persons in a single frame and return annotated frame + count"""
    results = model(frame, classes=[0], verbose=False, conf=CONFIDENCE_THRESHOLD)
    annotated_frame = results[0].plot()
    person_count = len(results[0].boxes)
    return annotated_frame, person_count

def run_person_detection():
    """Run standalone person detection with webcam"""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam not found!")
        return

    print("Person Detection is running... Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame!")
            break

        annotated_frame, person_count = detect_persons(frame)

        cv2.putText(annotated_frame, f'Persons: {person_count}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        cv2.imshow('Smart Surveillance - Person Detection', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_person_detection()