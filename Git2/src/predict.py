import tensorflow as tf
import cv2, os, numpy as np
import argparse

model = tf.keras.models.load_model("plant_disease_model.h5")

def predict_leaf_health(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return None, None

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error loading image {image_path}")
        return None, None

    img = cv2.resize(img, (128, 128)) / 255.0
    img = np.expand_dims(img, axis=0)
    prediction = model.predict(img)[0][0]
    label = "Healthy" if prediction < 0.5 else "Unhealthy"
    confidence = 1 - prediction if label == "Healthy" else prediction
    return label, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to the leaf image")
    args = parser.parse_args()
    label, confidence = predict_leaf_health(args.image)
    if label:
        print(f"Prediction: {label}, Confidence: {confidence:.2f}")
