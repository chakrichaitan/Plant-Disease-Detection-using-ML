import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras.models import load_model

try:
    model = load_model("cropnet_11.h5", custom_objects={'KerasLayer': hub.KerasLayer}, compile=False)
    print("✅ Model Loaded Successfully!")
    
    # ✅ Print model type
    print(f"🔍 Model Type: {type(model)}")
    
    # ✅ Print layers
    for i, layer in enumerate(model.layers):
        print(f"Layer {i}: {layer.name} | Type: {type(layer)}")

except Exception as e:
    print(f"❌ Error loading model: {e}")
