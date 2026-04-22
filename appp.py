import cv2
cap =cv2.VideoCapture("http://192.168.43.1:4747/video")

while True:
    ret, frame =cap.read()
    if not ret:
        break
    cv2.imshow("DroidCam", frame)

    if cv2.waitKey(1) ==27:
        break

cap.release()
cv2.destroyAllWindows()