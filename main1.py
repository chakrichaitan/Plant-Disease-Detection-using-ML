import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import tkinter as tk
from tkinter import filedialog
from tensorflow.keras.layers import Flatten
from tensorflow.keras.models import Model

# Load the trained model
model = load_model("plant_disease_model.h5")  # Ensure the model file is in the same folder

# Print model summary to check input shape
print(model.summary())

# Ensure the model has a Flatten layer before Dense layers
if not any(isinstance(layer, Flatten) for layer in model.layers):
    input_layer = model.input
    output_layer = Flatten()(model.output)  # Flatten output before Dense layers
    model = Model(inputs=input_layer, outputs=output_layer)

# Get expected input size from model
model_input_shape = model.input_shape  # Expected shape: (None, height, width, channels)
img_height, img_width = model_input_shape[1], model_input_shape[2]

# Class labels (Replace these with actual class names)
class_labels = ["Healthy", "Bacterial Spot", "Leaf Mold", "Septoria Leaf Spot", "Yellow Leaf Curl Virus"]  

# Function to predict plant disease
def predict_disease(img_path):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(img_height, img_width))  # Resize correctly
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0  # Normalize

    # Make prediction
    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(prediction, axis=1)[0]  # Get the highest probability class

    # Get class label
    predicted_class_label = class_labels[predicted_class_index] if predicted_class_index < len(class_labels) else f"Class {predicted_class_index}"

    # Print the result
    print(f"Predicted Class: {predicted_class_label}")

# Open a file dialog to browse for an image
def browse_image():
    root = tk.Tk()
    root.withdraw()  # Hide the root window
    img_path = filedialog.askopenfilename(title="Select a Leaf Image")  # Open file dialog
    
    if img_path:
        print(f"Selected Image: {img_path}")
        predict_disease(img_path)
    else:
        print("No image selected.")

# Run the browse function
browse_image()
