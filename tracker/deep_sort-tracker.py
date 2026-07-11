import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLOv8 model
model = YOLO('models/person_detect.pt')
# Initialize DeepSORT tracker
tracker = DeepSort(
    max_age=30,
    n_init=3,
    max_iou_distance=0.7,
    max_cosine_distance=0.3,
    nn_budget=100
)

# Unique colors for each track ID
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8)

def get_color(track_id):
    """Get unique color for each track ID"""
    idx = int(track_id) % 100
    return (int(COLORS[idx][0]), int(COLORS[idx][1]), int(COLORS[idx][2]))

def draw_track(frame, x1, y1, x2, y2, track_id, color):
    """Draw bounding box and track ID label"""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"Person #{track_id}"
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x1, y1 - 25), (x1 + lw, y1), color, -1)
    cv2.putText(frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame

def draw_path(frame, track_history, track_id, color):
    """Draw movement path for each tracked person"""
    points = track_history.get(track_id, [])
    for i in range(1, len(points)):
        thickness = max(1, int(3 * (i / len(points))))
        cv2.line(frame, points[i - 1], points[i], color, thickness)
    return frame

def draw_stats_panel(frame, active_tracks, frame_count, total_tracked):
    """Draw statistics panel"""
    cv2.rectangle(frame, (0, 0), (280, 80), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, 0), (280, 80), (255, 255, 255), 1)
    cv2.putText(frame, f"Active Tracks: {active_tracks}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Total Tracked: {total_tracked}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Frame: {frame_count}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return frame

def run_tracking():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam not found!")
        return

    print("DeepSORT Multi-Object Tracking is running...")
    print("Press 'q' to quit")
    print("-" * 40)

    frame_count = 0
    track_history = {}
    all_track_ids = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame!")
            break

        frame_count += 1

        # Run YOLOv8 detection — persons only
        results = model(frame, classes=[0], verbose=False)

        # Prepare detections for DeepSORT
        detections = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            w_box = x2 - x1
            h_box = y2 - y1
            detections.append(([x1, y1, w_box, h_box], confidence, 'person'))

        # Update DeepSORT tracker
        tracks = tracker.update_tracks(detections, frame=frame)

        active_tracks = 0

        for track in tracks:
            if not track.is_confirmed():
                continue

            active_tracks += 1
            track_id = track.track_id
            all_track_ids.add(track_id)

            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            color = get_color(track_id)

            # Draw bounding box and label
            frame = draw_track(frame, x1, y1, x2, y2, track_id, color)

            # Update path history
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if track_id not in track_history:
                track_history[track_id] = []
            track_history[track_id].append((cx, cy))

            # Keep last 50 points
            if len(track_history[track_id]) > 50:
                track_history[track_id].pop(0)

            # Draw movement path
            frame = draw_path(frame, track_history, track_id, color)

        # Draw stats panel
        frame = draw_stats_panel(frame, active_tracks,
                                  frame_count, len(all_track_ids))

        cv2.imshow('Smart Surveillance - DeepSORT Tracking', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("-" * 40)
    print(f"Total frames processed: {frame_count}")
    print(f"Total unique persons tracked: {len(all_track_ids)}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_tracking()