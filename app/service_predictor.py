# app/service_predictor.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os

# Load dataset
df = pd.read_csv('data/car_service_data.csv')



X = df.drop('Needs_Service', axis=1)
y = df['Needs_Service']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
os.makedirs('model', exist_ok=True)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model
print("Saving model...")
with open('model/car_service_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model saved.")

