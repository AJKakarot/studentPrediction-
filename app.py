"""
Student Performance Prediction - Flask Web Application
======================================================
This Flask app loads the trained model and provides a web form
for users to input student data and get pass/fail predictions.
"""

import os
import pickle
from flask import Flask, render_template, request, jsonify

# Initialize Flask app
app = Flask(__name__)

# Global variables for model and preprocessing
model_data = None


def load_model():
    """Load the trained model and preprocessing artifacts from pickle file."""
    global model_data
    model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Please run 'python train_model.py' first to train and save the model."
        )
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data


@app.route('/')
def index():
    """Render the main page with the prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction requests.
    Expects: study_time, attendance_pct, prev_marks
    Returns: pass/fail prediction
    """
    try:
        # Load model if not already loaded
        if model_data is None:
            load_model()
        
        # Get form data
        study_time = float(request.form.get('study_time', 2))
        attendance_pct = float(request.form.get('attendance_pct', 85))
        prev_marks = float(request.form.get('prev_marks', 12))
        
        # Validate input ranges
        study_time = max(1, min(4, study_time))
        attendance_pct = max(0, min(100, attendance_pct))
        prev_marks = max(0, min(20, prev_marks))
        
        # Ensure feature order matches training (study_time, attendance_pct, prev_marks)
        import numpy as np
        features = np.array([[study_time, attendance_pct, prev_marks]])
        
        model = model_data['model']
        use_scaler = model_data.get('use_scaler', False)
        scaler = model_data.get('scaler')
        
        if use_scaler and scaler is not None:
            features = scaler.transform(features)
        
        # Make prediction (0 = Fail, 1 = Pass)
        prediction = model.predict(features)[0]
        result = "Pass" if prediction == 1 else "Fail"
        
        # Get prediction probability if available
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            confidence = float(proba[1] if prediction == 1 else proba[0])
        else:
            confidence = 1.0
        
        return render_template(
            'index.html',
            prediction=result,
            confidence=round(confidence * 100, 1),
            study_time=study_time,
            attendance_pct=attendance_pct,
            prev_marks=prev_marks
        )
    
    except Exception as e:
        return render_template(
            'index.html',
            error=str(e),
            prediction=None
        )


@app.route('/health')
def health():
    """Health check endpoint for Render deployment."""
    return jsonify({"status": "ok"})


# Load model at startup (fail gracefully if not found)
if __name__ == '__main__':
    try:
        load_model()
        print("Model loaded successfully!")
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        print("App will run but predictions will fail until model is trained.")
    
    # Run with Flask dev server (use gunicorn for production)
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)
