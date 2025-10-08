from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Flatten
from tensorflow.keras.models import Model
import numpy as np
import os
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS

# Load the trained model
model = load_model("plant_disease_model.h5")

# Ensure the model has a Flatten layer
if not any(isinstance(layer, Flatten) for layer in model.layers):
    input_layer = model.input
    output_layer = Flatten()(model.output)
    model = Model(inputs=input_layer, outputs=output_layer)

# Get input shape
img_height, img_width = model.input_shape[1:3]

# Class labels (customize as needed)
class_labels = ["Healthy", "Bacterial Spot", "Leaf Mold", "Septoria Leaf Spot", "Yellow Leaf Curl Virus"]

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part in the request'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join("uploads", filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(file_path)

    # Preprocess image
    img = image.load_img(file_path, target_size=(img_height, img_width))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    # Predict
    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction, axis=1)[0]
    predicted_label = class_labels[predicted_index] if predicted_index < len(class_labels) else f"Class {predicted_index}"

    return jsonify({'prediction': predicted_label})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)