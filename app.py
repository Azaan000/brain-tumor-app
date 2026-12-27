import base64
import io
import os
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

ROOT = Path(__file__).parent
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]  # training folder order
model = None
_layers = []
_last_conv_idx = -1

if (ROOT / "model.keras").exists():
    import tensorflow as tf

    model = tf.keras.models.load_model(ROOT / "model.keras")
    _layers = [l for l in model.layers if l.__class__.__name__ != "InputLayer"]
    # Warm up model graph and locate last 4D feature-map layer for single-pass Grad-CAM
    _probe = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
    for _i, _layer in enumerate(_layers):
        _probe = _layer(_probe, training=False)
        if len(_probe.shape) == 4:
            _last_conv_idx = _i


def _render_heatmap(cam: np.ndarray, original: Image.Image) -> str:
    """Overlay a normalized [0, 1] Grad-CAM map onto the original RGB image."""
    heat = (
        np.array(
            Image.fromarray(np.uint8(cam * 255)).resize(original.size, Image.BILINEAR)
        )
        / 255.0
    )
    color = np.stack([heat, 1.0 - np.abs(heat - 0.5) * 2.0, 1.0 - heat], -1) * 255.0
    # Keep zero-activation regions un-tinted
    alpha = np.where(heat > 0.05, 0.15 + 0.5 * heat, 0.0)[..., None]
    out = np.uint8(np.array(original) * (1.0 - alpha) + color * alpha)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def predict_and_gradcam(batch: np.ndarray, original: Image.Image):
    """Run prediction and Grad-CAM in a single forward+backward pass when possible."""
    if _last_conv_idx >= 0 and hasattr(_layers[-1], "kernel"):
        x = tf.convert_to_tensor(batch)
        for layer in _layers[: _last_conv_idx + 1]:
            x = layer(x, training=False)
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = x
            for layer in _layers[_last_conv_idx + 1 : -1]:
                y = layer(y, training=False)
            head = _layers[-1]
            bias = head.bias if head.bias is not None else 0
            logits = tf.matmul(y, head.kernel) + bias
            probs = head.activation(logits) if head.activation is not None else logits
            index = int(tf.argmax(probs[0]))
            score = logits[:, index]
        grads = tape.gradient(score, x)
        scores = probs[0].numpy().tolist()
        if grads is None:
            return scores, None
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * x, axis=-1))[0].numpy()
        max_val = float(cam.max())
        if max_val <= 1e-8:
            return scores, None
        cam = cam / max_val
        return scores, _render_heatmap(cam, original)

    # Fallback for non-stack/Functional models
    scores = model.predict(batch, verbose=0)[0].tolist()
    return scores, None


@app.get("/")
def home():
    files = sorted((ROOT / "static" / "samples").glob("*"))
    samples = [
        url_for("static", filename=f"samples/{f.name}")
        for f in files
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return render_template(
        "index.html",
        samples=samples[:4],
        arch=model.name if model else "No model (demo)",
    )


@app.get("/health")
def health():
    return jsonify(
        ok=True,
        demo=model is None,
        model=model.name if model else None,
        classes=CLASSES,
    )


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify(error="Choose an MRI image first."), 400
    try:
        opened = Image.open(file.stream)
        image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        return jsonify(error="That file isn't a readable image. Use JPG or PNG."), 400

    start = time.perf_counter()
    scores, heatmap = [0.25] * len(CLASSES), None
    if model is not None:
        batch = np.array(image.resize((224, 224)), dtype="float32")[None]
        try:
            scores, heatmap = predict_and_gradcam(batch, image)
        except Exception:
            app.logger.exception("Prediction or Grad-CAM failed")
            scores = model.predict(batch, verbose=0)[0].tolist()
    ms = round((time.perf_counter() - start) * 1000)

    return jsonify(
        scores=dict(zip(CLASSES, scores)),
        demo=model is None,
        ms=None if model is None else ms,
        heatmap=heatmap,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is over 5 MB. Choose a smaller one."), 413


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug)
