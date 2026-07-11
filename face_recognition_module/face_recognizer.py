import cv2
import face_recognition
import numpy as np
import os
from datetime import datetime

# Path to known faces folder
KNOWN_FACES_DIR = "face_recognition_module/known_faces"

# Confidence threshold
TOLERANCE = 0.5

# Colors
KNOWN_COLOR = (0, 255, 0)    # Green for known person
UNKNOWN_COLOR = (0, 0, 255)  # Red for unknown person

def load_known_faces():
    """Load all known faces from known_faces directory"""
    known_encodings = []
    known_names = []

    print("[INFO] Loading known faces...")

    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.endswith((".jpg", ".jpeg", ".png")):
            name = os.path.splitext(filename)[0]
            image_path = os.path.join(KNOWN_FACES_DIR, filename)

            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)

            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(name)
                print(f"[INFO] Loaded face: {name}")
            else:
                print(f"[WARNING] No face found in {filename}")

    print(f"[INFO] Total known faces loaded: {len(known_names)}")
    return known_encodings, known_names

def draw_face_box(frame, top, right, bottom, left, name, color):
    """Draw bounding box and name label on detected face"""
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    cv2.rectangle(frame, (left, bottom), (right, bottom + 30), color, -1)
    cv2.putText(frame, name, (left + 5, bottom + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame

def draw_stats_panel(frame, known_count, unknown_count, frame_count):
    """Draw statistics panel"""
    cv2.rectangle(frame, (0, 0), (280, 90), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, 0), (280, 90), (255, 255, 255), 1)
    cv2.putText(frame, f"Known Persons: {known_count}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, KNOWN_COLOR, 2)
    cv2.putText(frame, f"Unknown Persons: {unknown_count}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, UNKNOWN_COLOR, 2)
    cv2.putText(frame, f"Frame: {frame_count}", (10, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return frame

def detect_faces(frame, known_encodings, known_names, frame_count):
    """Detect and recognize faces in a single frame — used by dashboard"""
    known_count = 0
    unknown_count = 0
    detected_faces = []

    # Process every 2nd frame for performance
    if frame_count % 2 == 0:
        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings_list = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings_list, face_locations):
            name = "Unknown"
            color = UNKNOWN_COLOR

            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, face_encoding)
                best_match_idx = np.argmin(distances)

                if distances[best_match_idx] < TOLERANCE:
                    name = known_names[best_match_idx]
                    color = KNOWN_COLOR
                    known_count += 1
                else:
                    unknown_count += 1
            else:
                unknown_count += 1

            detected_faces.append(name)

            # Scale back up
            top, right, bottom, left = face_location
            top *= 2
            right *= 2
            bottom *= 2
            left *= 2

            frame = draw_face_box(frame, top, right, bottom, left, name, color)

        # Alert for unknown
        if unknown_count > 0:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, h - 50), (w, h), UNKNOWN_COLOR, -1)
            cv2.putText(frame, f"WARNING: {unknown_count} UNKNOWN PERSON(S)!",
                       (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return frame, known_count, unknown_count, detected_faces

def run_face_recognition():
    """Run standalone face recognition with webcam"""
    known_encodings, known_names = load_known_faces()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam not found!")
        return

    print("Face Recognition System is running...")
    print("Press 'q' to quit")
    print("-" * 40)

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame!")
            break

        frame_count += 1
        frame, known_count, unknown_count, _ = detect_faces(
            frame, known_encodings, known_names, frame_count
        )

        frame = draw_stats_panel(frame, known_count, unknown_count, frame_count)

        cv2.imshow('Smart Surveillance - Face Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("-" * 40)
    print(f"Total frames processed: {frame_count}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_face_recognition()