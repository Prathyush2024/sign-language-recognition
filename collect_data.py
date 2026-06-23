import cv2
import mediapipe as mp
import numpy as np
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

DATASET_PATH = "dataset"
LETTER = input("Enter Label")          # CHANGE THIS A � Z
SAMPLES = 200         # per letter

os.makedirs(f"{DATASET_PATH}/{LETTER}", exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while count < SAMPLES:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            data = []
            for lm in hand.landmark:
                data.extend([lm.x, lm.y, lm.z])

            np.save(f"{DATASET_PATH}/{LETTER}/{count}.npy",
                    np.array(data))
            count += 1

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"Letter: {LETTER}  Count: {count}",
                (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0), 2)

    cv2.imshow("Collect ASL Data", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
