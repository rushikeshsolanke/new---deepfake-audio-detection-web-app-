import tensorflow as tf
import os

model_path = 'saved_model/model'
tflite_path = 'saved_model/model.tflite'

try:
    print(f"Loading model from {model_path}...")
    converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
    tflite_model = converter.convert()

    print(f"Saving TFLite model to {tflite_path}...")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print("Conversion successful!")
except Exception as e:
    print(f"Error converting model: {e}")
