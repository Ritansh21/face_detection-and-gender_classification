# check_faces.py
import os, cv2
EMP_DIR = "employees"
OUT = "debug_output"; os.makedirs(OUT, exist_ok=True)
cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face = cv2.CascadeClassifier(cascade)
if face.empty():
    print("ERROR: cannot load cascade:", cascade); raise SystemExit(1)
tot = 0; totf = 0
for person in sorted(os.listdir(EMP_DIR)):
    p = os.path.join(EMP_DIR, person)
    if not os.path.isdir(p): continue
    for f in sorted(os.listdir(p)):
        fp = os.path.join(p,f); img = cv2.imread(fp)
        tot += 1
        if img is None:
            print(f"[{person}] {f} -> cannot read")
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        r = face.detectMultiScale(g, scaleFactor=1.1, minNeighbors=4)
        print(f"[{person}] {f} -> faces detected: {len(r)}")
        if len(r)>0:
            for (x,y,w,h) in r:
                cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.imwrite(os.path.join(OUT, f"{person}__{f}"), img)
            totf += len(r)
print("Images checked:", tot, "Total faces found:", totf)
print("Annotated images saved to:", OUT)
