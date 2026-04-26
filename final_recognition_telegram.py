import os, cv2, time, threading, requests, smtplib
import numpy as np
from datetime import datetime
from email.message import EmailMessage
from collections import deque

def now_str():
    return datetime.now().strftime("%d-%m-%Y %H:%M:%S")

EMP_DIR = "employees"
ALERT_DIR = "alerts"
os.makedirs(ALERT_DIR, exist_ok=True)


EMAIL_USER = "himanshuvaidya566@gmail.com"
EMAIL_PASS = "ftxj sawl wmvl ccxt"
EMAIL_TO   = "himanshuvaidya25.pspl@gmail.com"


BOT_TOKEN = "8279766932:AAGoiMmuquMsDA7RpPXuVJSA5HVpVZ7QFsk"
CHAT_ID  = "2141313571"


CONF_THRESHOLD = 80        
HISTORY_LEN = 9
UNKNOWN_CONFIRM = 4
TRACK_TIMEOUT = 2.0

_beep_stop = threading.Event()

def beep_loop():
    import winsound
    while not _beep_stop.is_set():
        winsound.Beep(2000, 400)
        time.sleep(0.1)

def start_beep():
    if _beep_stop.is_set():
        _beep_stop.clear()
        threading.Thread(target=beep_loop, daemon=True).start()

def stop_beep():
    _beep_stop.set()


def send_telegram(text, image=None):
    try:
        if image:
            url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
            with open(image, "rb") as img:
                requests.post(url, data={
                    "chat_id": CHAT_ID,
                    "caption": text
                }, files={"photo": img})
        else:
            url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
            requests.post(url, data={
                "chat_id": CHAT_ID,
                "text": text
            })
    except Exception as e:
        print("Telegram error:", e)


def send_email(text, image):
    try:
        msg = EmailMessage()
        msg["From"] = EMAIL_USER
        msg["To"] = EMAIL_TO
        msg["Subject"] = f"Unknown Person Alert | {now_str()}"
        msg.set_content(f"Unknown Person Detected.\nTime: {now_str()}")

        if image:
            with open(image, "rb") as f:
                msg.add_attachment(f.read(), maintype="image", subtype="jpeg")

        s = smtplib.SMTP("smtp.gmail.com", 587)
        s.starttls()
        s.login(EMAIL_USER, EMAIL_PASS)
        s.send_message(msg)
        s.quit()
    except Exception as e:
        print("Email error:", e)


def train_model():
    faces, labels = [], []
    label_map = {}
    idx = 0

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    for person in sorted(os.listdir(EMP_DIR)):
        path = os.path.join(EMP_DIR, person)
        if not os.path.isdir(path):
            continue
        label_map[idx] = person

        for imgname in os.listdir(path):
            img = cv2.imread(os.path.join(path, imgname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces_rect = cascade.detectMultiScale(img, 1.1, 5)
            for (x,y,w,h) in faces_rect:
                face = cv2.resize(img[y:y+h, x:x+w], (200,200))
                face = cv2.equalizeHist(face)
                faces.append(face)
                labels.append(idx)
                break
        idx += 1

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    return recognizer, label_map, cascade


def main():
    print("SYSTEM STARTED")
    recognizer, label_map, face_cascade = train_model()

    cap = cv2.VideoCapture(0)

    name_history = deque(maxlen=HISTORY_LEN)
    conf_history = deque(maxlen=HISTORY_LEN)

    last_seen = time.time()
    alert_sent = False

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.resize(frame, (640,480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(80,80)
        )

        detected = False

        for (x,y,w,h) in faces:
            roi = cv2.resize(gray[y:y+h, x:x+w], (200,200))
            roi = cv2.equalizeHist(roi)

            label, conf = recognizer.predict(roi)
            conf_history.append(conf)
            avg_conf = sum(conf_history) / len(conf_history)

            if avg_conf < CONF_THRESHOLD:
                name = label_map[label]
            else:
                name = "Unknown"

            name_history.append(name)
            final_name = max(set(name_history), key=name_history.count)

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame,
                        f"{final_name} ({int(avg_conf)})",
                        (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)

            if final_name == "Unknown":
                detected = True
                if name_history.count("Unknown") >= UNKNOWN_CONFIRM and not alert_sent:
                    img_path = f"{ALERT_DIR}/alert_{datetime.now().strftime('%d%m%Y_%H%M%S')}.jpg"
                    cv2.imwrite(img_path, frame)
                    msg = f"UNKNOWN PERSON DETECTED\n Time: {now_str()}"
                    send_email(msg, img_path)
                    send_telegram(msg, img_path)
                    start_beep()
                    alert_sent = True
            else:
                stop_beep()
                alert_sent = False

            last_seen = time.time()

        if not detected and time.time() - last_seen > TRACK_TIMEOUT:
            stop_beep()
            alert_sent = False

        cv2.imshow("Final Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    stop_beep()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()