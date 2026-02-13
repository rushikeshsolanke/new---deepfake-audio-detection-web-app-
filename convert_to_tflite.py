import tensorflow as tf
import os

model_path = 'saved_model/model'
tflite_path = 'saved_model/model.tflite'

try:
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    # Create a concrete function with a fixed input shape
    run_model = tf.function(lambda x: model(x))
    concrete_func = run_model.get_concrete_function(
        tf.TensorSpec([1, 224, 224, 3], model.inputs[0].dtype)
    )

    # Convert the concrete function to TFLite
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    tflite_model = converter.convert()

    print(f"Saving TFLite model to {tflite_path}...")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print("Conversion successful!")
except Exception as e:
    print(f"Error converting model: {e}")
