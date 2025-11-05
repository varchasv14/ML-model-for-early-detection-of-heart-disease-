from flask import Flask, request, render_template, redirect, url_for
import numpy as np
import joblib

app = Flask(__name__)

# Load the saved model and scaler
model = joblib.load('Models\\gaussian_naive_bayes.pkl')
scaler = joblib.load('Models\\scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the input features from the form
    features = [float(x) for x in request.form.values()]
    
    # Convert to numpy array and reshape
    features_array = np.array(features).reshape(1, -1)
    
    # Scale the features
    scaled_features = scaler.transform(features_array)
    
    # Make prediction
    prediction = model.predict(scaled_features)[0]
    
    # Create a dictionary of patient data
    patient_data = {
        'Age': features[0],
        'Sex': 'Male' if features[1] == 1 else 'Female',
        'Chest Pain Type': features[2],
        'Resting Blood Pressure': features[3],
        'Cholesterol': features[4],
        'Fasting Blood Sugar > 120 mg/dl': 'Yes' if features[5] == 1 else 'No',
        'Resting ECG Results': features[6],
        'Maximum Heart Rate': features[7],
        'Exercise Induced Angina': 'Yes' if features[8] == 1 else 'No',
        'ST Depression': features[9],
        'Slope of Peak Exercise ST Segment': features[10],
        'Number of Major Vessels': features[11],
        'Thalassemia': features[12]
    }
    
    return render_template('results.html', prediction=prediction, patient_data=patient_data)

if __name__ == '__main__':
    app.run(debug=True)