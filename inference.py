import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
import numpy as np
from PIL import Image
import inspect
import argparse

# ---- Compatibility fix for models saved with older Keras versions ----
_original_dense_from_config = tf.keras.layers.Dense.from_config.__func__

@classmethod
def _patched_dense_from_config(cls, config):
    valid_args = set(inspect.signature(cls.__init__).parameters.keys()) - {'self', 'kwargs'}
    filtered = {k: v for k, v in config.items() if k in valid_args or k in (
        'name', 'trainable', 'dtype', 'units', 'activation', 'use_bias',
        'kernel_initializer', 'bias_initializer', 'kernel_regularizer',
        'bias_regularizer', 'kernel_constraint', 'bias_constraint'
    )}
    return cls(**filtered)

tf.keras.layers.Dense.from_config = _patched_dense_from_config
# ---- End compatibility fix ----

# Define CIFAR-10 classes
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

def preprocess_image(image_path):
    """
    Preprocess image to match EXACTLY how training data was fed to the model.

    The model was trained on raw CIFAR-10 uint8 images (32x32, values 0-255).
    The model internally handles:
      - Resizing to 96x96
      - MobileNetV2 preprocess_input (scaling to [-1, 1])

    So inference must feed raw uint8 pixels at 32x32 — no manual normalization.
    The key is to preserve the centre-crop aspect ratio before resizing,
    matching the distribution the model was trained on.
    """
    img = Image.open(image_path).convert('RGB')

    # Centre-crop to square (preserve aspect ratio before resize)
    w, h = img.size
    min_dim = min(w, h)
    left = (w - min_dim) // 2
    top  = (h - min_dim) // 2
    img = img.crop((left, top, left + min_dim, top + min_dim))

    # Resize to 32x32 using high-quality LANCZOS filter
    img = img.resize((32, 32), Image.LANCZOS)

    img_array = np.array(img, dtype=np.uint8)          # Keep as uint8 [0-255]
    img_array = np.expand_dims(img_array, axis=0)       # Shape: (1, 32, 32, 3)
    return img_array

def predict_image(image_path, model_path='cifar10_mobilenetv2.keras'):
    """Loads a saved model and predicts the class of an image."""

    # 1. Load model
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        return
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Preprocess image
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return
    try:
        img_array = preprocess_image(image_path)
    except Exception as e:
        print(f"Error processing image '{image_path}': {e}")
        return

    # 3. Predict
    predictions = model.predict(img_array, verbose=0)

    # 4. Display results
    predicted_idx  = np.argmax(predictions[0])
    confidence     = predictions[0][predicted_idx]
    predicted_class = class_names[predicted_idx]

    print(f"\nImage        : {image_path}")
    print(f"Predicted    : {predicted_class.upper()}")
    print(f"Confidence   : {confidence * 100:.2f}%")
    print("\nAll class probabilities (ranked):")
    ranked = sorted(zip(class_names, predictions[0]), key=lambda x: -x[1])
    for name, prob in ranked:
        bar = '#' * int(prob * 50)
        marker = " <-- TOP PICK" if name == predicted_class else ""
        print(f"  {name:<12} {prob * 100:6.2f}%  {bar}{marker}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='CIFAR-10 MobileNetV2 Inference')
    parser.add_argument('--image_path', type=str, default='OIP.jpg',
                        help='Path to image file (default: OIP.jpg)')
    parser.add_argument('--model_path', type=str, default='cifar10_mobilenetv2.keras',
                        help='Path to .keras model file')
    args = parser.parse_args()

    predict_image(args.image_path, model_path=args.model_path)