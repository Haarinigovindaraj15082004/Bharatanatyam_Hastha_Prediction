# Bharatanatyam Mudra Recognition using MediaPipe and ML

This project detects and classifies selected **Bharatanatyam Asamyuta Hastas** (single-hand gestures) in real time using a webcam, MediaPipe for hand landmark detection, and a machine learning model for classification.

## 🧠 Mudras Trained
- Pataka
- Chathura
- Karthari
- Soochi
- Trishul

You can extend this project by adding more gestures.

---

## 📁 Project Structure

project/
│
├── dataset/ # Contains collected CSVs of hand landmarks for each gesture
├── model/ # Trained gesture_model.pkl file stored here
├── save_landmarks.py # For collecting and saving hand landmark data
├── train_model.py # For training ML model on saved CSV data
├── predict.py # For real-time gesture prediction
├── requirements.txt # Python packages needed
└── README.md # This file

yaml
Copy
Edit

---

## 🔧 Installation

### 1. Clone the repo

```bash
git clone https://github.com/your-username/mudra-recognition.git
cd mudra-recognition
2. Create and activate virtual environment
bash
Copy
Edit
python -m venv .venv310
.\.venv310\Scripts\activate         # Windows
# source .venv310/bin/activate     # macOS/Linux
3. Install dependencies
bash
Copy
Edit
pip install -r requirements.txt
📸 Step 1: Collect Landmark Data
Run the script to collect hand gesture data using your webcam:

bash
Copy
Edit
python save_landmarks.py
Follow the prompts and show each mudra for a few seconds to save multiple frames.

🧪 Step 2: Train the Model
Once data is collected for all gestures, train the model:

bash
Copy
Edit
python train_model.py
This will generate gesture_model.pkl inside the model/ directory.

🤖 Step 3: Run Real-Time Gesture Prediction
Now test your trained model live using webcam:

bash
Copy
Edit
python predict.py
It will display the predicted gesture on the video screen. If confidence is below threshold, it shows:
"No clear gesture detected"

📝 Notes
Ensure good lighting while collecting data and predicting.

Keep hand centered in the webcam frame.

You can add more gestures by collecting new data and retraining.

📌 Requirements
Python 3.10+

OpenCV

MediaPipe

NumPy

pandas

scikit-learn

(Handled automatically by requirements.txt)

💡 Future Ideas
Add both hands detection

Use CNN or deep learning models

Build a GUI with Streamlit or Tkinter
