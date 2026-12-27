import base64
import io
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

ROOT = Path(__file__).parent
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]  # training folder order
model = None
if (ROOT / "model.keras").exists():
    import tensorflow as tf
    model = tf.keras.models.load_model(ROOT / "model.keras")


def gradcam(batch, index, original):
    """Works for models that are a straight stack of layers (base model may be nested)."""
    layers = [l for l in model.layers if l.__class__.__name__ != "InputLayer"]
    x = tf.convert_to_tensor(batch)
    last = -1
    for i, layer in enumerate(layers):
        x = layer(x, training=False)
        if len(x.shape) == 4:
            last = i
    x = tf.convert_to_tensor(batch)
    for layer in layers[: last + 1]:
        x = layer(x, training=False)
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = x
        for layer in layers[last + 1 :]:
            y = layer(y, training=False)
        score = y[:, index]
    weights = tf.reduce_mean(tape.gradient(score, x), axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * x, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    heat = np.array(Image.fromarray(np.uint8(cam * 255)).resize(original.size, Image.BILINEAR)) / 255
    color = np.stack([heat, 1 - np.abs(heat - 0.5) * 2, 1 - heat], -1) * 255
    alpha = 0.55 * heat[..., None]
    out = np.uint8(np.array(original) * (1 - alpha) + color * alpha)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def home():
    files = sorted((ROOT / "static" / "samples").glob("*"))
    samples = [url_for("static", filename=f"samples/{f.name}") for f in files
               if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    return render_template("index.html", samples=samples[:4],
                           arch=model.name if model else "No model (demo)")


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify(error="Choose an MRI image first."), 400
    try:
        image = Image.open(file.stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file isn't a readable image. Use JPG or PNG."), 400

    start = time.perf_counter()
    scores, heatmap = [0.25] * 4, None
    if model is not None:
        batch = np.array(image.resize((224, 224)), dtype="float32")[None]
        scores = model.predict(batch, verbose=0)[0].tolist()
    ms = round((time.perf_counter() - start) * 1000)
    if model is not None:
        try:
            heatmap = gradcam(batch, int(np.argmax(scores)), image)
        except Exception:
            app.logger.exception("Grad-CAM failed")
    return jsonify(scores=dict(zip(CLASSES, scores)), demo=model is None,
                   ms=None if model is None else ms, heatmap=heatmap)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is over 5 MB. Choose a smaller one."), 413


if __name__ == "__main__":
    app.run(debug=True)
