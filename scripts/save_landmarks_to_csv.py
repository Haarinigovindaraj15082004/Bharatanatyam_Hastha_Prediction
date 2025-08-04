
import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

gesture_name = input("Enter gesture name (e.g., Pataka): ")
csv_path = f"dataset/{gesture_name}.csv"
os.makedirs("dataset", exist_ok=True)

header = [f'x{i}' for i in range(21)] + [f'y{i}' for i in range(21)] + ['label']

cap = cv2.VideoCapture(0)
data = []

print("[INFO] Press 's' to save a frame, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Capture Landmarks", frame)
    key = cv2.waitKey(1)

    if key == ord('s') and results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            x = [lm.x for lm in hand_landmarks.landmark]
            y = [lm.y for lm in hand_landmarks.landmark]
            row = x + y + [gesture_name]
            data.append(row)
            print(f"✅ Frame saved for '{gesture_name}'")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

with open(csv_path, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(data)

print(f"📁 Saved {len(data)} entries to {csv_path}")