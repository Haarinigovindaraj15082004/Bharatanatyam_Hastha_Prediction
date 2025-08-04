import cv2
import mediapipe as mp
import pickle
import numpy as np

# Load model
with open('model/gesture_model.pkl', 'rb') as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.9)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
print("[INFO] Showing predictions... Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            x = [lm.x for lm in hand_landmarks.landmark]
            y = [lm.y for lm in hand_landmarks.landmark]
            input_data = np.array(x + y).reshape(1, -1)

             # Get prediction probabilities
            proba = model.predict_proba(input_data)[0]
            max_prob = np.max(proba)
            predicted_class = model.classes_[np.argmax(proba)]

            # Only display prediction if confidence is high
            if max_prob > 0.6:
                text = f"{predicted_class} ({max_prob:.2f})"
            else:
                text = "No clear gesture"
            cv2.putText(frame, text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Real-Time Gesture Prediction", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
