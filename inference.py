import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

MODEL_PATH = "model/model.keras"
IMG_SIZE   = (224, 224)
LABELS     = {0: "Cat", 1: "Dog"}

def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
    return model

def predict_image(model, img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array, verbose=0)
    confidence = float(prediction[0][0])
    if confidence > 0.5:
        label = "Dog"
        score  = confidence
    else:
        label = "Cat"
        score  = 1 - confidence
    return {"image": os.path.basename(img_path), "prediction": label, "confidence": round(score * 100, 2)}

def batch_inference(image_paths):
    model = load_model()
    results = []
    for img_path in image_paths:
        result = predict_image(model, img_path)
        results.append(result)
        print(f"Image: {result['image']} → {result['prediction']} ({result['confidence']}% confident)")
    return results

if __name__ == "__main__":
    sample_images = [
        "PetImages/Cat/1.jpg",
        "PetImages/Cat/2.jpg",
        "PetImages/Dog/1.jpg",
        "PetImages/Dog/2.jpg"
    ]
    batch_inference(sample_images)
