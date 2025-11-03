# app/app.py
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('model/car_service_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [float(request.form.get(f)) for f in ['mileage', 'engine_temp', 'brake_usage', 'avg_speed', 'fuel_efficiency','Days_Since_Last_Service']]
    prediction = model.predict([np.array(features)])
    
    if prediction[0] == 1:
        result = "⚠️ Your car needs servicing soon!"
    else:
        result = "✅ Your car is in good condition."

    return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
