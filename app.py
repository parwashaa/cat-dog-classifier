import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import io

app = Flask(__name__)

MODEL_PATH = "model/model.keras"
IMG_SIZE   = (224, 224)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded!")

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def predict(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array, verbose=0)
    confidence = float(prediction[0][0])
    if confidence > 0.5:
        label = "Dog"
        score = confidence
    else:
        label = "Cat"
        score = 1 - confidence
    return label, round(score * 100, 2)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Cat vs Dog Classifier API",
        "usage": "POST an image to /predict",
        "model": "MobileNetV2"
    })

@app.route("/predict", methods=["POST"])
def predict_route():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Only jpg, jpeg, png files allowed"}), 400

    filename = secure_filename(file.filename)
    temp_path = os.path.join("/tmp", filename)
    file.save(temp_path)

    label, confidence = predict(temp_path)
    os.remove(temp_path)

    return jsonify({
        "prediction": label,
        "confidence": confidence,
        "filename": filename
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
