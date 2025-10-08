import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import tkinter as tk
from tkinter import filedialog

# ✅ Fix: Define custom objects for TensorFlow Hub
custom_objects = {'KerasLayer': hub.KerasLayer}

# ✅ Fix: Load the model properly
try:
    model = load_model("cropnet_11.h5", custom_objects=custom_objects, compile=False)
    print("✅ Model Loaded Successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# ✅ Get model input size correctly
if isinstance(model.input_shape, list):
    img_height, img_width = model.input_shape[0][1], model.input_shape[0][2]
else:
    img_height, img_width = model.input_shape[1], model.input_shape[2]

print(f"📏 Model Input Shape: {img_height}x{img_width}")

# ✅ Define class labels (modify if needed)
class_labels = ["Healthy", "Bacterial Spot", "Leaf Mold", "Septoria Leaf Spot", "Yellow Leaf Curl Virus"]

# ✅ Function to predict plant disease
def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(img_height, img_width))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0  # Normalize

    # ✅ Predict
    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(prediction, axis=1)[0]

    # ✅ Get label
    predicted_class_label = class_labels[predicted_class_index] if predicted_class_index < len(class_labels) else f"Class {predicted_class_index}"
    print(f"🟢 Predicted Class: {predicted_class_label}")

# ✅ Function to browse and select an image
def browse_image():
    root = tk.Tk()
    root.withdraw()
    img_path = filedialog.askopenfilename(title="Select a Leaf Image")  

    if img_path:
        print(f"📸 Selected Image: {img_path}")
        predict_disease(img_path)
    else:
        print("❌ No image selected.")

# ✅ Run image selection
browse_image()
