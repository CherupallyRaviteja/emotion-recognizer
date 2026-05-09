import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load models
emotion_model = load_model("model/emotion_model.h5")
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Emotion labels
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = face / 255.0
        face = np.reshape(face, (1,48,48,1))

        predictions = emotion_model.predict(face)[0]
        emotion_index = np.argmax(predictions)
        emotion = emotion_labels[emotion_index]
        confidence = predictions[emotion_index] * 100

        # Draw rectangle
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

        # Display emotion + confidence
        label = f"{emotion} ({confidence:.2f}%)"
        cv2.putText(frame, label, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # Show confidence bars
        for i, prob in enumerate(predictions):
            cv2.rectangle(frame,
                (10, 30 + i*25),
                (int(prob*200), 50 + i*25),
                (0,255,0), -1)
            cv2.putText(frame,
                f"{emotion_labels[i]}: {prob*100:.1f}%",
                (210, 45 + i*25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255,255,255), 1)

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
