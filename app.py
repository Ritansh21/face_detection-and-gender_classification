import os
import cv2
import time
import base64
import torch
import numpy as np
from collections import deque
from scipy.spatial.distance import cosine

from flask import Flask, jsonify, send_file, send_from_directory
from flask_cors import CORS

from facenet_pytorch import InceptionResnetV1
from insightface.app import FaceAnalysis

from tracker_utils import PersistentTracker
from pymongo import MongoClient
from datetime import datetime

# ================= MONGODB =================
try:
    mongo_client = MongoClient("mongodb+srv://primin:Nagpur1%40@cluster0.m3sizqg.mongodb.net/", serverSelectionTimeoutMS=2000)
    mongo_client.server_info() # Forces connection test immediately
    mongo_db = mongo_client["cctv_db"]
    logs_collection = mongo_db["logs"]
    emp_collection = mongo_db["employees"]
    print("[INFO] Connected to MongoDB Atlas successfully")
except Exception as e:
    print(f"[WARN] MongoDB connection failed (check your Atlas IP whitelist!): {e}")
    mongo_db = None
    logs_collection = None
    emp_collection = None

# ================= CONFIG =================
EMP_DIR = "Employees"
FACE_THRESHOLD = 0.80
IDENTITY_HISTORY = 10
UNKNOWN_CONFIRM_FRAMES = 8
MIN_FACE_SIZE = 90

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= FLASK =================
app = Flask(__name__)
CORS(app)

# ================= GLOBALS =================
known_embs, known_names = [], []
identity_buffer = {}
unknown_counter = {}
alerts_history = []
logged_tracks = set()
cap = None

# ================= MODELS =================
print("[INFO] Loading InsightFace...")
face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0, det_size=(640, 640))

print("[INFO] Loading FaceNet...")
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
tracker = PersistentTracker()


import base64

def load_known_faces():
    """Load employee embeddings from MongoDB."""
    global known_embs, known_names
    embs, names = [], []
    print("[INFO] Loading employee dataset from Database...")

    if emp_collection is None:
        print("[WARN] MongoDB missing. Cannot load employees.")
        known_embs, known_names = [], []
        return [], []

    try:
        employees = list(emp_collection.find({}))
    except Exception as e:
        print(f"[ERROR] Failed to fetch employees: {e}")
        known_embs, known_names = [], []
        return [], []

    for emp in employees:
        person = emp.get("name")
        images = emp.get("images", [])
        for b64_img in images:
            try:
                img_data = base64.b64decode(b64_img)
                nparr = np.frombuffer(img_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is None: continue

                faces = face_app.get(img)
                if not faces: continue

                f = faces[0]
                x1, y1, x2, y2 = map(int, f.bbox)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img.shape[1], x2)
                y2 = min(img.shape[0], y2)
                crop = img[y1:y2, x1:x2]
                if crop.size == 0: continue

                crop = cv2.resize(crop, (160, 160))
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop = torch.tensor(crop).permute(2, 0, 1).float() / 255
                crop = crop.unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    emb = resnet(crop).cpu().numpy()[0]

                emb = emb / np.linalg.norm(emb)
                embs.append(emb)
                names.append(person)
            except Exception as e:
                print(f"[ERROR] Failed to process image for {person}: {e}")

    print(f"[INFO] Loaded {len(embs)} known face embeddings from Database!")
    known_embs, known_names = embs, names
    return embs, names


def recognize(emb, known_embs, known_names):
    if not known_embs:
        return "Unknown"

    dists = [cosine(emb, k) for k in known_embs]
    idx = np.argmin(dists)
    return known_names[idx] if dists[idx] < FACE_THRESHOLD else "Unknown"


def process_frame(frame):
    """Run detection/recognition on a single frame."""
    global identity_buffer, unknown_counter, alerts_history

    if frame is None:
        return []

    faces = face_app.get(frame)
    detections = []

    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox)
        if (x2 - x1) < MIN_FACE_SIZE or (y2 - y1) < MIN_FACE_SIZE:
            continue

        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop = cv2.resize(crop, (160, 160))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop = torch.tensor(crop).permute(2, 0, 1).float() / 255
        crop = crop.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            emb = resnet(crop).cpu().numpy()[0]

        emb = emb / np.linalg.norm(emb)

        track_id = tracker.update(emb)
        tracker.cleanup()

        name = recognize(emb, known_embs, known_names)
        if track_id not in identity_buffer:
            identity_buffer[track_id] = deque(maxlen=IDENTITY_HISTORY)
        identity_buffer[track_id].append(name)

        final_name = max(set(identity_buffer[track_id]), key=identity_buffer[track_id].count)
        gender = "Male" if face.gender == 1 else "Female"

        is_alert = False
        if final_name == "Unknown":
            unknown_counter[track_id] = unknown_counter.get(track_id, 0) + 1
            if unknown_counter[track_id] == UNKNOWN_CONFIRM_FRAMES:
                if logs_collection is not None:
                    try:
                        logs_collection.insert_one({
                            "track_id": int(track_id),
                            "status": "Unknown",
                            "gender": gender,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "alert": True
                        })
                    except Exception as e:
                        print("[ERROR] MongoDB insert failed:", e)
                
                alerts_history.append({
                    "time": time.strftime("%H:%M:%S"),
                    "message": f"Unknown {gender} detected - ID: {track_id}",
                    "track_id": track_id,
                })
                is_alert = True
        else:
            if track_id not in logged_tracks:
                if logs_collection is not None:
                    try:
                        logs_collection.insert_one({
                            "track_id": int(track_id),
                            "name": final_name,
                            "status": "Known",
                            "gender": gender,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "alert": False
                        })
                    except Exception as e:
                        print("[ERROR] MongoDB insert failed:", e)
                logged_tracks.add(track_id)
            unknown_counter[track_id] = 0

        detections.append({
            "track_id": int(track_id),
            "name": final_name,
            "status": "Known" if final_name != "Unknown" else "Unknown",
            "gender": gender,
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "alert": is_alert,
        })

    return detections


def init_camera():
    """Initialize camera with multiple backends/indices."""
    global cap

    if cap is not None and cap.isOpened():
        return True

    if cap is not None:
        cap.release()
        cap = None

    # Allow user override via env
    env_idx = os.environ.get("CAMERA_INDEX")
    env_backend = os.environ.get("CAMERA_BACKEND")

    def parse_backend(name: str):
        mapping = {
            "dshow": cv2.CAP_DSHOW,
            "msmf": cv2.CAP_MSMF,
            "any": cv2.CAP_ANY,
            "default": cv2.CAP_ANY,
            "vfw": cv2.CAP_VFW,
        }
        return mapping.get(name.lower(), cv2.CAP_ANY)

    camera_configs = []

    # If user specified, try that first
    if env_idx is not None:
        idx = int(env_idx)
        backend = parse_backend(env_backend) if env_backend else cv2.CAP_ANY
        camera_configs.append((idx, backend))

    # Default search order (Windows priority: MSMF -> DSHOW -> ANY)
    default_indices = [0, 1, 2, 3]
    default_backends = [
        cv2.CAP_MSMF,
        cv2.CAP_DSHOW,
        cv2.CAP_ANY,
    ]
    for idx in default_indices:
        for backend in default_backends:
            camera_configs.append((idx, backend))

    # Also try without specifying backend (OpenCV chooses default)
    for idx in default_indices:
        camera_configs.append((idx, None))

    for idx, backend in camera_configs:
        try:
            if backend is None:
                print(f"[INFO] Trying camera {idx} with default backend")
                cam = cv2.VideoCapture(idx)
            else:
                print(f"[INFO] Trying camera {idx} backend {backend}")
                cam = cv2.VideoCapture(idx, backend)

            if not cam.isOpened():
                print(f"[WARN] Camera {idx} backend {backend} failed to open")
                cam.release()
                continue

            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cam.set(cv2.CAP_PROP_FPS, 30)

            ok, test_frame = cam.read()
            if ok and test_frame is not None:
                cap = cam
                print(f"[INFO] Camera {idx} opened (backend={backend})")
                return True
            else:
                print(f"[WARN] Camera {idx} backend {backend} opened but returned empty frame")
                cam.release()
        except Exception as e:
            print(f"[ERROR] Camera {idx} backend {backend} failed: {e}")
            if 'cam' in locals():
                cam.release()

    print("[ERROR] No camera could be initialized")
    cap = None
    return False


# ================= ROUTES =================
@app.route("/")
def index():
    return send_file("index.html")


@app.route("/styles.css")
def styles():
    return send_from_directory(".", "styles.css")


@app.route("/app.js")
def app_js():
    return send_from_directory(".", "app.js")


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(".", "favicon.ico") if os.path.exists("favicon.ico") else ("", 204)


@app.route("/api/status")
def status():
    return jsonify({
        "status": "running",
        "camera_active": cap is not None and cap.isOpened() if cap else False,
        "known_faces_count": len(known_names),
    })


@app.route("/api/camera/init", methods=["POST"])
def init_camera_endpoint():
    success = init_camera()
    return jsonify({
        "success": success,
        "message": "Camera initialized" if success else "Failed to initialize camera",
    })


@app.route("/api/detections", methods=["GET"])
def get_detections():
    global cap

    if cap is None or not cap.isOpened():
        if not init_camera():
            return jsonify({
                "error": "Camera not available. Ensure it is connected and not used by another app.",
                "detections": [],
                "frame": None,
            }), 503

    ret, frame = cap.read()
    if not ret or frame is None:
        print("[WARN] Failed to read frame; retrying init")
        if not init_camera():
            return jsonify({
                "error": "Failed to read from camera",
                "detections": [],
                "frame": None,
            }), 503
        ret, frame = cap.read()
        if not ret or frame is None:
            return jsonify({"detections": [], "frame": None})

    detections = process_frame(frame)

    # Encode frame
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    frame_base64 = base64.b64encode(buffer).decode("utf-8") if ok else None

    return jsonify({
        "detections": detections,
        "frame": f"data:image/jpeg;base64,{frame_base64}" if frame_base64 else None,
        "timestamp": time.time(),
    })


@app.route("/api/alerts", methods=["GET"])
def get_alerts():
    return jsonify({"alerts": alerts_history[-10:]})


@app.route("/api/alerts/clear", methods=["POST"])
def clear_alerts():
    global alerts_history
    alerts_history = []
    return jsonify({"status": "cleared"})


@app.route("/api/employees", methods=["GET"])
def get_employees():
    if emp_collection is not None:
        try:
            emps = list(emp_collection.find({}, {"_id": 0, "images": 0})) # hide huge images array
            return jsonify({"employees": emps})
        except Exception as e:
            return jsonify({"error": str(e), "employees": []})
    return jsonify({"employees": []})

@app.route("/api/employees/reload", methods=["POST"])
def reload_employees():
    load_known_faces()
    return jsonify({"status": "success", "known_faces": len(known_names)})


if __name__ == "__main__":
    load_known_faces()
    print("[INFO] Starting Flask server on http://localhost:5000")
    print("[INFO] Camera will be initialized on first request or POST /api/camera/init")
    try:
        app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
    finally:
        if cap is not None:
            cap.release()
            print("[INFO] Camera released")
