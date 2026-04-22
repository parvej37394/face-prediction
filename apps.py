import pickle
import cv2
import numpy as np

# model load
model = pickle.load(open("face_model.pkl", "rb"))

# face cascade
face_cased = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# camera (choose one)
# cap = cv2.VideoCapture(0)
cap = cv2.VideoCapture("tcp://192.168.43.1:4747/video")

labels = ['Angry','Happy','Sad','Neutral']

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cased.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = face.flatten().reshape(1,-1)

        prediction = model.predict(face)
        label = labels[prediction[0]]

        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Mobile Face Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()