# app.py
import os
import time
import json
import threading
import traceback
import sqlite3
from datetime import datetime
from functools import wraps
from flask import Flask, render_template, Response, request, jsonify, send_file, redirect, url_for, session, flash
import cv2
import numpy as np

from camera import VideoCaptureAsync
from model_utils import load_vgg_model, predict_frame

# ---------------- CONFIG ----------------
MODEL_PATH = r"E:\jarvis_stream\static\model\train_VGG16.h5"   # update if needed
MODEL_INPUT_SIZE = (224, 224)
CLASS_NAMES = ["normal", "anomaly"]  # ensure correct ordering if you used different order in training

ALERT_THRESHOLD = 0.80   # UI allows tuning at runtime
ALERT_COOLDOWN_SECONDS = 30
ALERT_SAVE_DIR = "alerts"
ALERT_DB = "alerts.db"

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(ALERT_SAVE_DIR, exist_ok=True)

# Simple credentials (change via environment variables in production)
DEFAULT_USER = os.environ.get("JARVIS_USER", "admin")
DEFAULT_PASS = os.environ.get("JARVIS_PASS", "jarvis123")

# Session secret key (override in env for production)
SECRET_KEY = os.environ.get("JARVIS_SECRET_KEY", "replace_this_with_a_real_secret")
# ----------------------------------------

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = SECRET_KEY

capture_manager = None
capture_lock = threading.Lock()
model = None

last_alert_time = None
latest_alert = None
latest_confidences = None
latest_prediction = None

# ---------- DB helpers ----------
def init_db():
    conn = sqlite3.connect(ALERT_DB)
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        label TEXT,
        confidence REAL,
        image_path TEXT,
        notified INTEGER DEFAULT 0
    )
    ''')
    conn.commit()
    conn.close()

init_db()

def save_alert_to_db(timestamp, label, confidence, image_path, notified=0):
    conn = sqlite3.connect(ALERT_DB)
    c = conn.cursor()
    c.execute('INSERT INTO alerts (timestamp,label,confidence,image_path,notified) VALUES (?,?,?,?,?)',
              (timestamp, label, confidence, image_path, notified))
    conn.commit()
    rowid = c.lastrowid
    conn.close()
    return rowid

def get_recent_alerts(limit=50):
    conn = sqlite3.connect(ALERT_DB)
    c = conn.cursor()
    c.execute('SELECT id,timestamp,label,confidence,image_path,notified FROM alerts ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    alerts = []
    for r in rows:
        alerts.append({
            "id": r[0],
            "timestamp": r[1],
            "label": r[2],
            "confidence": r[3],
            "image_path": r[4],
            "notified": bool(r[5])
        })
    return alerts

# ---------- Utility: login required ----------
def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("logged_in"):
            return fn(*args, **kwargs)
        # redirect to login page and preserve original path in next
        return redirect(url_for('login', next=request.path))
    return wrapper

# ---------- Notification helpers (placeholders) ----------
def background_notify(alert_record):
    # keep lightweight: notifications are optional and configured via other vars
    try:
        # placeholder - if you configure webhook/email handlers, add them here
        try:
            conn = sqlite3.connect(ALERT_DB)
            c = conn.cursor()
            c.execute('UPDATE alerts SET notified=? WHERE timestamp=? AND label=?', (1, alert_record['timestamp'], alert_record['label']))
            conn.commit()
            conn.close()
        except Exception:
            pass
    except Exception:
        print("Error in background_notify:", traceback.format_exc())

# ---------- Model & streaming logic ----------
def ensure_model_loaded():
    global model
    if model is None:
        model = load_vgg_model(MODEL_PATH)

def _get_anomaly_index(class_names):
    lower_names = [c.lower() for c in class_names]
    if 'anomaly' in lower_names:
        return lower_names.index('anomaly')
    if len(class_names) >= 2:
        return 1
    return 0

def check_for_alerts(preds, frame, class_names):
    """
    Trigger alert when anomaly probability >= ALERT_THRESHOLD.
    """
    global last_alert_time, latest_alert
    try:
        anomaly_idx = _get_anomaly_index(class_names)
        anomaly_prob = float(preds[anomaly_idx])
        now = datetime.utcnow()

        if anomaly_prob < ALERT_THRESHOLD:
            return

        if last_alert_time and (now - last_alert_time).total_seconds() < ALERT_COOLDOWN_SECONDS:
            return

        ts = now.strftime("%Y%m%dT%H%M%SZ")
        filename = f"alert_{ts}_{int(anomaly_prob*100)}.jpg"
        path = os.path.join(ALERT_SAVE_DIR, filename)
        try:
            cv2.imwrite(path, frame)
        except Exception:
            _, enc = cv2.imencode('.jpg', frame)
            with open(path, 'wb') as f:
                f.write(enc.tobytes())

        timestamp_iso = now.isoformat() + "Z"
        rowid = save_alert_to_db(timestamp_iso, class_names[anomaly_idx], anomaly_prob, path, notified=0)

        latest_alert = {
            "id": rowid,
            "timestamp": timestamp_iso,
            "label": class_names[anomaly_idx],
            "confidence": anomaly_prob,
            "image_path": path
        }
        last_alert_time = now

        t = threading.Thread(target=background_notify, args=(latest_alert,), daemon=True)
        t.start()

        print(f"[ALERT] {timestamp_iso} label={class_names[anomaly_idx]} conf={anomaly_prob:.3f} saved={path}")
    except Exception:
        print("Error in check_for_alerts:", traceback.format_exc())

def annotate_frame(frame, preds_vector, class_names):
    import cv2
    h, w = frame.shape[:2]
    overlay_h = 70
    top_idx = int(np.argmax(preds_vector))
    anomaly_idx = _get_anomaly_index(class_names)
    anomaly_prob = float(preds_vector[anomaly_idx])
    if anomaly_prob >= ALERT_THRESHOLD:
        color = (0, 0, 255)
    else:
        color = (0, 200, 0)
    cv2.rectangle(frame, (0, h-overlay_h), (w, h), (10,10,10), -1)
    label = f"{class_names[top_idx]}: {preds_vector[top_idx]*100:.1f}%"
    cv2.putText(frame, label, (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    bar_x = 10
    bar_y = h - 20
    bar_w = w - 20
    seg_w = int(bar_w / len(preds_vector)) if len(preds_vector) > 0 else bar_w
    for i, p in enumerate(preds_vector):
        seg_x = bar_x + i*seg_w
        seg_h = int(p * 20)
        cv2.rectangle(frame, (seg_x, bar_y - seg_h), (seg_x + seg_w - 5, bar_y), color, -1)
        cv2.putText(frame, f"{class_names[i]} {p*100:.0f}%", (seg_x, bar_y - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    return frame

def generate_mjpeg():
    global capture_manager, latest_prediction, latest_confidences
    ensure_model_loaded()
    while True:
        with capture_lock:
            cap = capture_manager
        if cap is None:
            time.sleep(0.1)
            continue
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.05)
            continue
        try:
            preds = predict_frame(model, frame, CLASS_NAMES, target_size=MODEL_INPUT_SIZE, debug=False)
            if preds is None:
                preds = np.ones(len(CLASS_NAMES), dtype=np.float32) / float(len(CLASS_NAMES))
            preds = np.asarray(preds, dtype=np.float32).squeeze()
            s = float(np.sum(preds))
            if s <= 0:
                preds = np.ones(len(CLASS_NAMES), dtype=np.float32) / float(len(CLASS_NAMES))
            else:
                preds = preds / (s + 1e-12)
            latest_confidences = preds.tolist()
            latest_prediction = {"label": CLASS_NAMES[int(np.argmax(preds))], "confidence": float(preds[int(np.argmax(preds))])}
            check_for_alerts(preds, frame, CLASS_NAMES)
            annotated = annotate_frame(frame, preds, CLASS_NAMES)
        except Exception as e:
            print("Prediction error:", e)
            annotated = frame.copy()

        ret2, jpeg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret2:
            continue
        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)

# ---------- Scan helper (factorized) ----------
def scan_video_file_local(file_path, frame_skip=5, thresh=ALERT_THRESHOLD):
    """
    Scans a video file and returns a dict with detections list.
    This uses predict_frame and check_for_alerts to reuse same code path.
    """
    ensure_model_loaded()
    cap = cv2.VideoCapture(file_path)
    idx = 0
    processed = 0
    detections = []
    # allow scanning without creating duplicate alerts too quickly
    global last_alert_time
    last_alert_time = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1
        if idx % frame_skip != 0:
            continue
        processed += 1
        preds = predict_frame(model, frame, CLASS_NAMES, target_size=MODEL_INPUT_SIZE)
        preds = np.asarray(preds, dtype=np.float32).squeeze()
        s = float(np.sum(preds))
        if s <= 0:
            preds = np.ones(len(CLASS_NAMES), dtype=np.float32) / float(len(CLASS_NAMES))
        else:
            preds = preds / (s + 1e-12)
        anomaly_idx = _get_anomaly_index(CLASS_NAMES)
        anomaly_prob = float(preds[anomaly_idx])
        if anomaly_prob >= thresh:
            check_for_alerts(preds, frame, CLASS_NAMES)
            if latest_alert:
                detections.append(latest_alert.copy())
    cap.release()
    return {"file": file_path, "frames_scanned": processed, "detections_count": len(detections), "detections": detections}

# ---------- Flask routes ----------
@app.route('/login', methods=['GET', 'POST'])
def login():
    # simple login form
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')
        # compare with defaults (or env overrides)
        if username == DEFAULT_USER and password == DEFAULT_PASS:
            session['logged_in'] = True
            session['user'] = username
            next_url = request.args.get('next') or url_for('index')
            return redirect(next_url)
        else:
            flash('Invalid credentials', 'danger')
            return render_template('login.html')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/')
@login_required
def index():
    return render_template('index.html', class_names=CLASS_NAMES, alert_threshold=ALERT_THRESHOLD, user=session.get('user'))

@app.route('/scan')
@login_required
def scan_page():
    # serves a separate HTML page with upload form to call scan
    return render_template('scan.html', alert_threshold=ALERT_THRESHOLD)

@app.route('/upload_scan', methods=['POST'])
@login_required
def upload_scan():
    """
    Accepts multipart/form-data with file field 'video'.
    Optional form fields: frame_skip (int), alert_threshold (float)
    Returns JSON with scan results.
    """
    if 'video' not in request.files:
        return jsonify({"ok": False, "error": "no file uploaded"}), 400
    f = request.files['video']
    fname = f.filename
    if not fname:
        return jsonify({"ok": False, "error": "invalid filename"}), 400
    # save uploaded file
    save_path = os.path.join(UPLOAD_DIR, f"{int(time.time())}_{os.path.basename(fname)}")
    f.save(save_path)

    # parse optional params
    try:
        frame_skip = int(request.form.get('frame_skip', 5))
    except Exception:
        frame_skip = 5
    try:
        thresh = float(request.form.get('alert_threshold', ALERT_THRESHOLD))
    except Exception:
        thresh = ALERT_THRESHOLD

    result = scan_video_file_local(save_path, frame_skip=frame_skip, thresh=thresh)
    return jsonify({"ok": True, "result": result})

@app.route('/scan_file', methods=['POST'])
@login_required
def scan_file_api():
    """
    Legacy API endpoint for scanning by JSON (keeps old behavior).
    POST JSON: { "file_path": "E:/jarvis_stream/test.mp4", "frame_skip": 5, "alert_threshold": 0.8 }
    """
    payload = request.json or {}
    file_path = payload.get('file_path')
    frame_skip = int(payload.get('frame_skip', 5))
    thresh = float(payload.get('alert_threshold', ALERT_THRESHOLD))

    if not file_path or not os.path.exists(file_path):
        return jsonify({"ok": False, "error": "file not found"}), 400

    result = scan_video_file_local(file_path, frame_skip=frame_skip, thresh=thresh)
    return jsonify({"ok": True, "result": result})

@app.route('/start', methods=['POST'])
@login_required
def start_stream():
    global capture_manager
    payload = request.json or {}
    source_type = payload.get("source_type", "device")
    width = payload.get("width", 640)
    height = payload.get("height", 480)
    with capture_lock:
        if capture_manager:
            try:
                capture_manager.stop()
            except Exception:
                pass
            capture_manager = None
        if source_type == "device":
            device_index = int(payload.get("device_index", 0))
            src = device_index
        elif source_type == "ip":
            ip_url = payload.get("ip_url", "")
            src = ip_url
        else:
            return jsonify({"ok": False, "error": "unknown source_type"}), 400
        capture_manager = VideoCaptureAsync(src, width, height)
        capture_manager.start()
    return jsonify({"ok": True})

@app.route('/stop', methods=['POST'])
@login_required
def stop_stream():
    global capture_manager
    with capture_lock:
        if capture_manager:
            capture_manager.stop()
            capture_manager = None
    return jsonify({"ok": True})

@app.route('/video_feed')
@login_required
def video_feed():
    return Response(generate_mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/latest_prediction')
@login_required
def latest_pred():
    global latest_confidences, latest_prediction, latest_alert
    return jsonify({
        "latest": latest_prediction,
        "confidences": latest_confidences,
        "class_names": CLASS_NAMES,
        "latest_alert": latest_alert
    })

@app.route('/alerts', methods=['GET'])
@login_required
def alerts_list():
    limit = int(request.args.get('limit', 50))
    alerts = get_recent_alerts(limit)
    return jsonify({"alerts": alerts})

@app.route('/alerts/image/<int:alert_id>')
@login_required
def alerts_image(alert_id):
    conn = sqlite3.connect(ALERT_DB)
    c = conn.cursor()
    c.execute('SELECT image_path FROM alerts WHERE id = ?', (alert_id,))
    r = c.fetchone()
    conn.close()
    if not r or not r[0]:
        return jsonify({"error": "not found"}), 404
    path = r[0]
    if not os.path.exists(path):
        return jsonify({"error": "image not found"}), 404
    return send_file(path, mimetype='image/jpeg')

@app.route('/set_threshold', methods=['POST'])
@login_required
def set_threshold():
    global ALERT_THRESHOLD
    payload = request.json or {}
    try:
        new_t = float(payload.get('threshold'))
        if 0.0 <= new_t <= 1.0:
            ALERT_THRESHOLD = new_t
            return jsonify({"ok": True, "threshold": ALERT_THRESHOLD})
        else:
            return jsonify({"ok": False, "error": "threshold must be between 0.0 and 1.0"}), 400
    except Exception:
        return jsonify({"ok": False, "error": "invalid value"}), 400

if __name__ == '__main__':
    print("Loading model (this may take a while)...")
    ensure_model_loaded()
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)