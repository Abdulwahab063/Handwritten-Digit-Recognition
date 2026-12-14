
import os
import webbrowser
import numpy as np
import tensorflow as tf

from threading import Timer
from flask import Flask, request, jsonify, render_template
from PIL import Image, ImageOps
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(
    app.root_path,
    "handwritten_digit_cnn.keras"
)

# Load trained CNN model
model = tf.keras.models.load_model(MODEL_PATH)


# Improved image preprocessing
def preprocess_image(image_file):

    # 1. Open image and convert to grayscale
    image = Image.open(image_file).convert("L")

    # 2. Improve image contrast
    image = ImageOps.autocontrast(image, cutoff=1)

    img_array = np.array(image)

    # 3. Estimate background brightness from image borders
    border = np.concatenate([
        img_array[0, :],
        img_array[-1, :],
        img_array[:, 0],
        img_array[:, -1]
    ])

    background = np.median(border)

    # 4. Detect the digit
    if background > 127:
        # Light background, dark digit
        mask = img_array < max(0, background - 35)
    else:
        # Dark background, light digit
        mask = img_array > min(255, background + 35)

    # Fallback if foreground detection fails
    if np.count_nonzero(mask) < 10:
        mask = img_array < 128

    # 5. Find digit boundaries
    y_coords, x_coords = np.where(mask)

    if len(x_coords) == 0:
        raise ValueError(
            "No digit detected. Please upload a clearer image."
        )

    x_min = x_coords.min()
    x_max = x_coords.max() + 1
    y_min = y_coords.min()
    y_max = y_coords.max() + 1

    # 6. Crop around the digit
    digit = Image.fromarray(
        (mask * 255).astype(np.uint8)
    )

    digit = digit.crop((x_min, y_min, x_max, y_max))

    # 7. Resize while maintaining proportions
    digit.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # 8. Center digit on a 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    x_offset = (28 - digit.width) // 2
    y_offset = (28 - digit.height) // 2

    canvas.paste(digit, (x_offset, y_offset))

    # 9. Normalize pixel values
    final_array = np.array(
        canvas,
        dtype="float32"
    ) / 255.0

    # 10. Prepare CNN input
    final_array = final_array.reshape(1, 28, 28, 1)

    return final_array


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({
            "error": "Please upload an image"
        }), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({
            "error": "Please select an image"
        }), 400

    try:
        # Improved preprocessing
        img_array = preprocess_image(file)

        # CNN prediction
        predictions = model.predict(
            img_array,
            verbose=0
        )[0]

        digit = int(np.argmax(predictions))
        confidence = float(predictions[digit]) * 100

        return jsonify({
            "digit": digit,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":

    # Automatically open the website
    Timer(
        1,
        lambda: webbrowser.open(
            "http://127.0.0.1:5000"
        )
    ).start()

    app.run(
        debug=True,
        use_reloader=False
    )
