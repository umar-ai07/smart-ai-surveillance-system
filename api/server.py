import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request, send_file, abort
from functools import wraps
from datetime import datetime
import sqlite3
import time

app = Flask(__name__)

# API Key for authentication
API_KEY = "surveillance_api_key_2026"

# System start time
START_TIME = time.time()

# API Key authentication decorator
def require_api_key(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        key = request.headers.get('X-API-Key')
        if not key or key != API_KEY:
            return jsonify({
                "error": "Unauthorized",
                "message": "Valid API key required in X-API-Key header"
            }), 401
        return f(*args, **kwargs)
    return decorated

# Rate limiting
request_counts = {}
RATE_LIMIT = 60  # requests per minute

def check_rate_limit(ip):
    """Check if IP has exceeded rate limit"""
    current_time = time.time()
    if ip not in request_counts:
        request_counts[ip] = []

    # Remove requests older than 1 minute
    request_counts[ip] = [t for t in request_counts[ip]
                          if current_time - t < 60]

    if len(request_counts[ip]) >= RATE_LIMIT:
        return False

    request_counts[ip].append(current_time)
    return True

def rate_limit(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        ip = request.remote_addr
        if not check_rate_limit(ip):
            return jsonify({
                "error": "Rate limit exceeded",
                "message": f"Maximum {RATE_LIMIT} requests per minute"
            }), 429
        return f(*args, **kwargs)
    return decorated

def get_db():
    """Get database connection"""
    db_path = "database/surveillance.db"
    if not os.path.exists(db_path):
        return None
    return sqlite3.connect(db_path)

# ==================== ROUTES ====================

@app.route('/')
def index():
    """API root endpoint"""
    return jsonify({
        "name": "Smart AI Surveillance API",
        "version": "1.0.0",
        "developer": "Muhammad Umar Farooq Khan",
        "endpoints": [
            "GET  /status",
            "GET  /detections",
            "GET  /snapshot/<id>",
            "POST /alert",
        ]
    })

@app.route('/status')
@require_api_key
@rate_limit
def get_status():
    """GET /status — System health and uptime"""
    uptime_seconds = int(time.time() - START_TIME)
    uptime_minutes = uptime_seconds // 60
    uptime_hours   = uptime_minutes // 60

    return jsonify({
        "status": "online",
        "uptime": {
            "seconds": uptime_seconds,
            "minutes": uptime_minutes,
            "hours":   uptime_hours
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "system": "Smart AI Surveillance & Threat Detection System"
    })

@app.route('/detections')
@require_api_key
@rate_limit
def get_detections():
    """GET /detections — Retrieve recent detections"""
    limit = request.args.get('limit', 20, type=int)
    threat_type = request.args.get('type', None)

    conn = get_db()
    if not conn:
        return jsonify({
            "error": "Database not found",
            "message": "Database will be available after first detection"
        }), 404

    try:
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
        detections = [dict(zip(columns, row)) for row in rows]

        return jsonify({
            "status": "success",
            "count": len(detections),
            "detections": detections
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route('/snapshot/<int:detection_id>')
@require_api_key
@rate_limit
def get_snapshot(detection_id):
    """GET /snapshot/<id> — Retrieve saved snapshot image"""
    conn = get_db()
    if not conn:
        return jsonify({"error": "Database not found"}), 404

    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT snapshot_path FROM detections
            WHERE id = ?
        """, (detection_id,))

        row = cursor.fetchone()
        if not row:
            return jsonify({"error": "Detection not found"}), 404

        snapshot_path = row[0]
        if not snapshot_path or not os.path.exists(snapshot_path):
            return jsonify({"error": "Snapshot file not found"}), 404

        return send_file(snapshot_path, mimetype='image/jpeg')

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route('/alert', methods=['POST'])
@require_api_key
@rate_limit
def trigger_alert():
    """POST /alert — Trigger manual alert"""
    data = request.get_json()

    if not data:
        return jsonify({
            "error": "Bad request",
            "message": "JSON body required"
        }), 400

    threat_type = data.get('threat_type', 'manual')
    message     = data.get('message', 'Manual alert triggered')
    severity    = data.get('severity', 'medium')

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[MANUAL ALERT] {threat_type.upper()} | {severity} | {message} | {timestamp}")

    return jsonify({
        "status":      "success",
        "message":     "Alert triggered successfully",
        "alert": {
            "threat_type": threat_type,
            "severity":    severity,
            "message":     message,
            "timestamp":   timestamp
        }
    })

# Error handlers
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    print("=" * 50)
    print("Smart AI Surveillance REST API")
    print("Developer: Muhammad Umar Farooq Khan")
    print(f"API Key: {API_KEY}")
    print("Endpoints:")
    print("  GET  /status")
    print("  GET  /detections")
    print("  GET  /snapshot/<id>")
    print("  POST /alert")
    print("=" * 50)
    app.run(host='0.0.0.0', port=5000, debug=False)