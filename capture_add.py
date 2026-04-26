import cv2, os, base64
from datetime import datetime
try:
    from pymongo import MongoClient
except ImportError:
    pass

name = input("Enter person name: ").strip()
emp_id = input("Enter Employee ID: ").strip()

try:
    client = MongoClient("mongodb+srv://primin:Nagpur1%40@cluster0.m3sizqg.mongodb.net/", serverSelectionTimeoutMS=2000)
    db = client["cctv_db"]
    emp_collection = db["employees"]
    emp_data = {
        "name": name,
        "employee_id": emp_id,
        "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    emp_collection.update_one({"name": name}, {"$set": emp_data}, upsert=True)
    print("[INFO] Registered employee in MongoDB")
except Exception as e:
    print("[WARN] MongoDB connection or insert failed:", e)
    client = None

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

count = 0
print("Press 'c' to capture face | 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    cv2.imshow("Face Capture", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == ord('c') and len(faces) > 0:
        x,y,w,h = faces[0]
        # Grab color face with an expanded margin to give context to InsightFace
        margin = int(0.3 * w)
        y1 = max(0, y - margin)
        y2 = min(frame.shape[0], y + h + margin)
        x1 = max(0, x - margin)
        x2 = min(frame.shape[1], x + w + margin)
        
        face_crop = frame[y1:y2, x1:x2].copy()
        face_crop = cv2.resize(face_crop, (200, 200))
        
        if client:
            _, buffer = cv2.imencode('.jpg', face_crop)
            b64_img = base64.b64encode(buffer).decode('utf-8')
            emp_collection.update_one({"name": name}, {"$push": {"images": b64_img}})
            print("Saved face to MongoDB Database:", count)
        else:
            print("Cannot save face (No MongoDB connect)")
        
        count += 1

    elif k == ord('q') or count >= 15:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Done capture.")