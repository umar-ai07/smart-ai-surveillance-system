import cv2
import os
import numpy as np
from datetime import datetime

def get_timestamp():
    """Get current timestamp as formatted string"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_filename_timestamp():
    """Get timestamp for use in filenames"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(path):
    """Create directory if it does not exist"""
    os.makedirs(path, exist_ok=True)
    return path

def resize_frame(frame, width=640, height=480):
    """Resize frame to given dimensions"""
    return cv2.resize(frame, (width, height))

def draw_timestamp(frame):
    """Draw current timestamp on frame"""
    timestamp = get_timestamp()
    h, w = frame.shape[:2]
    cv2.putText(frame, timestamp,
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1)
    return frame

def calculate_fps(prev_time):
    """Calculate FPS from previous frame time"""
    current_time = datetime.now().timestamp()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    return fps, current_time

def draw_fps(frame, fps):
    """Draw FPS on frame"""
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2)
    return frame

def save_frame(frame, folder, prefix="frame"):
    """Save a frame as image file"""
    ensure_dir(folder)
    filename = f"{folder}/{prefix}_{get_filename_timestamp()}.jpg"
    cv2.imwrite(filename, frame)
    return filename

def get_frame_dimensions(cap):
    """Get webcam frame width and height"""
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return width, height

def hex_to_bgr(hex_color):
    """Convert hex color to BGR for OpenCV"""
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (b, g, r)

def is_valid_image(path):
    """Check if image file exists and is valid"""
    if not os.path.exists(path):
        return False
    img = cv2.imread(path)
    return img is not None