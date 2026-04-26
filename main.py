import os
import cv2
import time
import torch
import numpy as np
from collections import deque
from scipy.spatial.distance import cosine
from facenet_pytorch import InceptionResnetV1
from insightface.app import FaceAnalysis

from tracker_utils import PersistentTracker
from telegram_alert import send_telegram_alert

# config
EMP_DIR = "Employees"
FACE_THRESHOLD = 0.80
IDENTITY_HISTORY = 10
UNKNOWN_CONFIRM_FRAMES = 8
MIN_FACE_SIZE = 90

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LOAD MODELS
print("[INFO] Loading InsightFace...")
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

print("[INFO] Loading FaceNet...")
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

tracker = PersistentTracker()

# LOAD EMPLOYEES
def load_known_faces():
    embs, names = [], []
    print("[INFO] Loading employee dataset...")

    for person in os.listdir(EMP_DIR):
        pdir = os.path.join(EMP_DIR, person)
        if not os.path.isdir(pdir):
            continue

        for img_name in os.listdir(pdir):
            img = cv2.imread(os.path.join(pdir, img_name))
            if img is None:
                continue

            faces = app.get(img)
            if not faces:
                continue

            f = faces[0]
            x1,y1,x2,y2 = map(int, f.bbox)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop = cv2.resize(crop, (160,160))
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = torch.tensor(crop).permute(2,0,1).float()/255
            crop = crop.unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                emb = resnet(crop).cpu().numpy()[0]

            emb = emb / np.linalg.norm(emb)
            embs.append(emb)
            names.append(person)

    print(f"[INFO] Loaded {len(embs)} known faces")
    return embs, names

def recognize(emb, known_embs, known_names):
    if not known_embs:
        return "Unknown"

    dists = [cosine(emb, k) for k in known_embs]
    idx = np.argmin(dists)
    return known_names[idx] if dists[idx] < FACE_THRESHOLD else "Unknown"

#  MAIN 
def main():
    known_embs, known_names = load_known_faces()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(" Camera not accessible")
        return

    print(" Camera opened successfully")
    print(" CCTV Started | Press Q to exit")

    identity_buffer = {}
    unknown_counter = {}

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] Empty frame")
            time.sleep(0.1)
            continue

        faces = app.get(frame)

        for face in faces:
            x1,y1,x2,y2 = map(int, face.bbox)
            if (x2-x1) < MIN_FACE_SIZE or (y2-y1) < MIN_FACE_SIZE:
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
            crop = torch.tensor(crop).permute(2,0,1).float()/255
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

            final_name = max(
                set(identity_buffer[track_id]),
                key=identity_buffer[track_id].count
            )

            if final_name == "Unknown":
                unknown_counter[track_id] = unknown_counter.get(track_id, 0) + 1
                if unknown_counter[track_id] == UNKNOWN_CONFIRM_FRAMES:
                    send_telegram_alert(frame, track_id)
            else:
                unknown_counter[track_id] = 0

            gender = "Male" if face.gender == 1 else "Female"
            label = f"ID {track_id} | {final_name} | {gender}"

            color = (0,0,255) if final_name == "Unknown" else (0,255,0)
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,label,(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

        cv2.imshow("Real-Time CCTV System", frame)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            print("[INFO] Closing camera")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

