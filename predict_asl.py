import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyttsx3
import threading
import time


model = joblib.load("model/asl_model.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(1)
speaking = False

def speak_thread(text):
    engine = pyttsx3.init()   # re-init each time
    engine.say(text)
    engine.runAndWait()

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            data = []
            for lm in hand.landmark:
                data.extend([lm.x, lm.y, lm.z])

            prediction = model.predict([np.array(data)])
            current_prediction = prediction[0]

            cv2.putText(frame, f"ASL: {prediction[0]}",
                        (30,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                        (0,255,0), 3)
            # speaking = True
            print(current_prediction)
            # threading.Thread(target=speak_thread, args=(current_prediction,), daemon=True).start()
            # time.sleep(4)
           
            

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
    frame = cv2.resize(frame, (480, 320))
    cv2.imshow("ASL A-Z Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
