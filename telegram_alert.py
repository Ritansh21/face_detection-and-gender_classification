# telegram_alert.py
import cv2
import requests
import time
import os

BOT_TOKEN = "8279766932:AAGoiMmuquMsDA7RpPXuVJSA5HVpVZ7QFsK"
CHAT_ID   = "2141313571"

ALERT_DIR = "alerts"
os.makedirs(ALERT_DIR, exist_ok=True)

alerted_ids = set()

def send_telegram_alert(frame, track_id):
    if track_id in alerted_ids:
        return

    img_path = f"{ALERT_DIR}/unknown_{track_id}_{int(time.time())}.jpg"
    cv2.imwrite(img_path, frame)

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    caption = (
        "UNKNOWN PERSON DETECTED\n"
        f" ID: {track_id}\n"
        f" {time.strftime('%d-%m-%Y %H:%M:%S')}"
    )

    try:
        with open(img_path, "rb") as img:
            requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": caption},
                files={"photo": img},
                timeout=3
            )
        alerted_ids.add(track_id)
        print(f"[ALERT] Telegram sent for ID {track_id}")
    except Exception as e:
        print("[Telegram Error]", e)
