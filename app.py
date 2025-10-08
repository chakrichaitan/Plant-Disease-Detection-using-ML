from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import json

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MODEL_PATH = 'model1.h5'
CLASS_INDICES_PATH = 'class_indices.json'

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model and class indices at startup
model = None
class_indices = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Load the TensorFlow model"""
    global model
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        print(" Model loaded successfully!")
    except Exception as e:
        print(f"L Error loading model: {e}")
        model = None

def load_class_indices():
    """Load class labels from JSON file"""
    global class_indices
    try:
        with open(CLASS_INDICES_PATH, "r") as f:
            class_indices = json.load(f)
            # Ensure the key is an integer for correct mapping
            class_indices = {int(k): v for k, v in class_indices.items()}
        print(" Class indices loaded successfully!")
    except FileNotFoundError:
        print("  Class indices JSON not found. Using class numbers instead.")
        class_indices = None

def preprocess_image(image_path, target_size=(224, 224)):
    """Load and preprocess an image for prediction."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("L Error: Could not load the image.")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB
    image = cv2.resize(image, target_size)  # Resize to model input size
    image = image / 255.0  # Normalize pixel values
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Preprocess the image
            image = preprocess_image(filepath)
            
            # Make prediction
            predictions = model.predict(image)
            predicted_class = np.argmax(predictions)
            confidence = float(np.max(predictions) * 100)
            
            # Get class label
            if class_indices:
                predicted_label = class_indices.get(predicted_class, f"Class {predicted_class}")
            else:
                predicted_label = f"Class {predicted_class}"
            
            # Clean up - remove the uploaded file
            os.remove(filepath)
            
            return jsonify({
                'status': 'success',
                'prediction': predicted_label,
                'confidence': confidence
            })
            
        except Exception as e:
            # Clean up in case of error
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'File type not allowed'}), 400

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    if model is not None:
        return jsonify({'status': 'healthy', 'model_loaded': True})
    return jsonify({'status': 'unhealthy', 'model_loaded': False}), 500

# Load model and class indices when starting the app
load_model()
load_class_indices()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)