import sqlite3
import os
from datetime import datetime

# Database path
DB_PATH = "database/surveillance.db"

def init_database():
    """Initialize database and create tables if not exist"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Detections table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            threat_type   TEXT    NOT NULL,
            confidence    REAL    NOT NULL,
            timestamp     TEXT    NOT NULL,
            snapshot_path TEXT,
            camera_id     INTEGER DEFAULT 0,
            notes         TEXT
        )
    """)

    # Alerts table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            threat_type TEXT NOT NULL,
            message     TEXT NOT NULL,
            severity    TEXT NOT NULL,
            timestamp   TEXT NOT NULL,
            resolved    INTEGER DEFAULT 0
        )
    """)

    # Face logs table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_logs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            person_name   TEXT    NOT NULL,
            status        TEXT    NOT NULL,
            timestamp     TEXT    NOT NULL,
            snapshot_path TEXT
        )
    """)

    conn.commit()
    conn.close()
    print("[DB] Database initialized successfully!")

def save_detection(threat_type, confidence, snapshot_path=None, camera_id=0, notes=None):
    """Save detection event to database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO detections (threat_type, confidence, timestamp, snapshot_path, camera_id, notes)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (threat_type, confidence, timestamp, snapshot_path, camera_id, notes))

    detection_id = cursor.lastrowid
    conn.commit()
    conn.close()

    print(f"[DB] Detection saved: {threat_type} | {confidence:.2f} | {timestamp}")
    return detection_id

def save_alert(threat_type, message, severity="high"):
    """Save alert to database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO alerts (threat_type, message, severity, timestamp)
        VALUES (?, ?, ?, ?)
    """, (threat_type, message, severity, timestamp))

    conn.commit()
    conn.close()
    print(f"[DB] Alert saved: {threat_type} | {severity} | {timestamp}")

def save_face_log(person_name, status, snapshot_path=None):
    """Save face recognition log to database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO face_logs (person_name, status, timestamp, snapshot_path)
        VALUES (?, ?, ?, ?)
    """, (person_name, status, timestamp, snapshot_path))

    conn.commit()
    conn.close()
    print(f"[DB] Face log saved: {person_name} | {status} | {timestamp}")

def get_recent_detections(limit=20, threat_type=None):
    """Get recent detections from database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    if threat_type:
        cursor.execute("""
            SELECT * FROM detections
            WHERE threat_type = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (threat_type, limit))
    else:
        cursor.execute("""
            SELECT * FROM detections
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))

    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    conn.close()

    return [dict(zip(columns, row)) for row in rows]

def get_alerts(limit=20, resolved=False):
    """Get alerts from database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM alerts
        WHERE resolved = ?
        ORDER BY timestamp DESC
        LIMIT ?
    """, (1 if resolved else 0, limit))

    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    conn.close()

    return [dict(zip(columns, row)) for row in rows]

def get_stats():
    """Get overall statistics from database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Total detections
    cursor.execute("SELECT COUNT(*) FROM detections")
    total_detections = cursor.fetchone()[0]

    # Detections by type
    cursor.execute("""
        SELECT threat_type, COUNT(*) as count
        FROM detections
        GROUP BY threat_type
        ORDER BY count DESC
    """)
    by_type = dict(cursor.fetchall())

    # Total alerts
    cursor.execute("SELECT COUNT(*) FROM alerts")
    total_alerts = cursor.fetchone()[0]

    # Total face logs
    cursor.execute("SELECT COUNT(*) FROM face_logs")
    total_face_logs = cursor.fetchone()[0]

    conn.close()

    return {
        "total_detections": total_detections,
        "detections_by_type": by_type,
        "total_alerts": total_alerts,
        "total_face_logs": total_face_logs
    }

def save_snapshot(frame, threat_type):
    """Save snapshot image on threat detection"""
    import cv2
    os.makedirs("snapshots", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"snapshots/{threat_type}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print(f"[DB] Snapshot saved: {filename}")
    return filename

if __name__ == "__main__":
    init_database()
    print("[DB] Testing database...")

    # Test save detection
    save_detection("weapon", 0.95, notes="Test detection")
    save_detection("fire", 0.87, notes="Test fire")
    save_alert("weapon", "Weapon detected in camera 1", "high")

    # Test get stats
    stats = get_stats()
    print(f"[DB] Stats: {stats}")

    print("[DB] All tests passed!")