from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Model path
model_path = 'model.pkl'

def get_model():
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except:
            return None
    return None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    model = get_model()
    if model is None:
        return "Model not found. Please train the model first.", 500
    
    try:
        # Extract features from form
        features = [
            float(request.form.get('baseline_value')),
            float(request.form.get('accelerations')),
            float(request.form.get('fetal_movement')),
            float(request.form.get('uterine_contractions')),
            float(request.form.get('light_decelerations')),
            float(request.form.get('severe_decelerations')),
            float(request.form.get('prolongued_decelerations')),
            float(request.form.get('abnormal_short_term_variability')),
            float(request.form.get('mean_value_of_short_term_variability')),
            float(request.form.get('percentage_of_time_with_abnormal_long_term_variability')),
            float(request.form.get('mean_value_of_long_term_variability')),
            float(request.form.get('histogram_width')),
            float(request.form.get('histogram_min')),
            float(request.form.get('histogram_max')),
            float(request.form.get('histogram_number_of_peaks')),
            float(request.form.get('histogram_number_of_zeroes')),
            float(request.form.get('histogram_mode')),
            float(request.form.get('histogram_mean')),
            float(request.form.get('histogram_median')),
            float(request.form.get('histogram_variance')),
            float(request.form.get('histogram_tendency'))
        ]
        
        final_features = [np.array(features)]
        prediction = model.predict(final_features)
        
        # prediction is 1.0 (Normal), 2.0 (Suspect), 3.0 (Pathological)
        result = int(prediction[0])
        
        health_status = ""
        if result == 1:
            health_status = "Normal"
            color = "#4CAF50"
        elif result == 2:
            health_status = "Suspect"
            color = "#FFC107"
        else:
            health_status = "Pathological"
            color = "#F44336"
            
        return render_template('result.html', prediction=health_status, color=color)
    
    except Exception as e:
        return f"Error during prediction: {str(e)}", 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
