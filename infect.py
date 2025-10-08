import tensorflow as tf
import numpy as np
import cv2
import json
import tkinter as tk
from tkinter import filedialog

def load_model(model_path):
    """Load a trained .h5 model."""
    try:
        model = tf.keras.models.load_model(model_path)
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        print("✅ Model loaded successfully!")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def preprocess_image(image_path, target_size=(224, 224)):
    """Load and preprocess an image for prediction."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("❌ Error: Could not load the image. Check the path.")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB
    image = cv2.resize(image, target_size)  # Resize to model input size
    image = image / 255.0  # Normalize pixel values
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

def load_class_indices(json_path):
    """Load class labels from a JSON file."""
    try:
        with open(json_path, "r") as f:
            class_indices = json.load(f)
        # Ensure the key is an integer for correct mapping
        class_indices = {int(k): v for k, v in class_indices.items()}
        return class_indices
    except FileNotFoundError:
        print("⚠️ Class indices JSON not found. Using class numbers instead.")
        return None

def browse_image():
    """Open a file dialog to select an image."""
    root = tk.Tk()
    root.withdraw()  # Hide the root window
    file_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    return file_path

def predict_disease(model, image_path, class_indices_path=None):
    """Predict the plant disease from an image."""
    if not image_path:
        print("❌ No image selected.")
        return
    
    image = preprocess_image(image_path)
    
    predictions = model.predict(image)
    predicted_class = np.argmax(predictions)

    # Load class labels if available
    class_labels = load_class_indices(class_indices_path) if class_indices_path else None
    if class_labels:
        predicted_label = class_labels.get(predicted_class, f"Class {predicted_class}")
    else:
        predicted_label = f"Class {predicted_class}"

    print(f"🟢 Disease Name: {predicted_label} | Confidence: {np.max(predictions) * 100:.2f}%")
    return predicted_label

if __name__ == "__main__":
    # Set your model and class indices file paths
    model_path = "model1.h5"  # Change this to your model file
    class_indices_path = "class_indices.json"  # Optional: Change if you have a class mapping file

    # Disable TensorFlow warnings (optional)
    import os
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

    # Load model
    model = load_model(model_path)
    
    if model:
        # Browse and select an image
        image_path = browse_image()
        
        # Predict disease if an image is selected
        if image_path:
            predict_disease(model, image_path, class_indices_path)
