import pickle
import cv2
import numpy as np
from flask import Flask , render_template , request

app = Flask(__name__)


#model data load
model = pickle.load(open("face_model.pkl" , "rb"))

#Load face
face_cased =cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

#vide capture
cap =cv2.VideoCapture(0)

#Mobile camera
cap = cv2.VideoCapture("tcp://192.168.43.1:4747/video")

#Label
labels = ['Angry','Happy','Sad','Neutral']

while True:
    ret , frame = cap.read()
    if not ret:
        print("camera note working")
        break

    gray = cv2.cvtColor(frame , cv2.COLOR_BGR2GRAY)

    faces = face_cased.detectMultiScale(gray , 1.3 , 5)
    for (x , y , w, h) in faces:
        face = gray[y:y+h , x:x+w]
        face = cv2.resize(face , (48,48))
        face = face.flatten().reshape(1,-1)


        prediction = model.predict(face)
        label = labels[prediction[0]]

        cv2.rectgngle(frame ,(x,y) , (x+w , y+h), (0,255,0),2)
        cv2.putText(frame , label, (x , y-10) ,
                    cv2.FONT_HERSHEY_SIMPLEX , 0.9,(0,255, 0) , 2)
        
        cv2.imshow("Mobile Face etecor", frame)
        if cv2.waitkey(1) & 0xFF ==ord('q'):

            break

cap.release()
cv2.destroyAllWindows()
                    
        










"""

calass="jhsjhs"
@app.route('/')
        if cv2.waitkey(1) & 0FF ==ord('q'):
def home():
    return "Face Emotion App Running!"

@app.route('/predict' , methods =['POST'])
def predict():
    try:
        #Example input (
        data = request.form['data']
        data =np.array(data.split(","), dtype = float).reshape(1,-1)

        prediction = model.predict(data)
        return f"Prediction: {prediction}"
    
    except:
        return "Error in prediction"
    
if __name__ =="__main__":
    app.run(debug=True)
    """