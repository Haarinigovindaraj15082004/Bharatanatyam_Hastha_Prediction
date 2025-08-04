import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

# Merge all CSVs
files = ['dataset/pataka.csv', 'dataset/trishul.csv', 'dataset/soochi.csv', 'dataset/karthari.csv', 'dataset/chathura.csv' ]
df = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)

X = df.drop('label', axis=1)
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

print(f"✅ Trained with accuracy: {model.score(X_test, y_test):.2f}")

# Save the model
os.makedirs("model", exist_ok=True)
with open('model/gesture_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("📁 Model saved as model/gesture_model.pkl")
