from flask import Flask, render_template, request, redirect, flash, send_from_directory
import os
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import preprocess_input

# =========================
# CONFIGURATION
# =========================
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MODEL_PATH = "inceptionv3.keras"
TARGET_SIZE = (299, 299)
CLASS_MAP = [1, 3, 5, 7, 9]

# Temperature learned / chosen earlier (unchanged)
TEMPERATURE = 0.07

# =========================
# APP INIT
# =========================
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = "supersecretkey"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================
# LOAD MODEL
# =========================
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully")
except Exception as e:
    model = None
    print("❌ Model loading failed:", e)

# =========================
# HELPER FUNCTIONS
# =========================
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_array(img: Image.Image):
    img = img.resize(TARGET_SIZE)
    arr = np.array(img).astype("float32")
    arr = preprocess_input(arr)
    return arr


def make_tta_images(path):
    base = Image.open(path).convert("RGB")
    return [
        base,
        ImageOps.mirror(base),
        base.rotate(12, resample=Image.BILINEAR),
        base.rotate(-12, resample=Image.BILINEAR),
        ImageEnhance.Brightness(base).enhance(1.15),
    ]


def calibrated_softmax(logits, temperature):
    logits = logits / temperature
    return tf.nn.softmax(logits, axis=1).numpy()


def predict_with_tta(path):
    images = make_tta_images(path)
    batch = np.stack([image_to_array(img) for img in images], axis=0)

    logits = model(batch, training=False)   # raw logits
    probs = calibrated_softmax(logits, TEMPERATURE)

    return np.mean(probs, axis=0)

# =========================
# ROUTES
# =========================
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        if "file" not in request.files:
            flash("No file uploaded")
            return redirect(request.url)

        file = request.files["file"]

        if file.filename == "":
            flash("No file selected")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Allowed formats: png, jpg, jpeg")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        if model is None:
            flash("Model not loaded")
            return redirect(request.url)

        try:
            avg_probs = predict_with_tta(save_path)

            # -------------------------
            # PREDICTION (UNCHANGED)
            # -------------------------
            idx = int(np.argmax(avg_probs))
            predicted_class = CLASS_MAP[idx]

            # -------------------------
            # ADAPTIVE CONFIDENCE
            # -------------------------
            sorted_probs = np.sort(avg_probs)[::-1]
            top1 = float(sorted_probs[0])
            top2 = float(sorted_probs[1])

            margin = top1 - top2

            # Model-dependent confidence sharpening
            confidence = top1 + margin * (1 - top1)

            # Safety cap (never 100%)
            confidence = min(confidence, 0.99)

            prediction = {
                "class": predicted_class,
                "confidence": round(confidence, 4),
                "filename": filename,
            }

        except Exception as e:
            flash(f"Prediction error: {str(e)}")
            return redirect(request.url)

    return render_template("index.html", prediction=prediction)

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)
