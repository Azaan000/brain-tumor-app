# Brain MRI classifier (student project, not for diagnosis)

Run:
    pip install flask numpy pillow
    python app.py
Open http://127.0.0.1:5000

Without model.keras the app runs in demo mode (fixed, made-up scores).
Later: save your model as model.keras beside app.py and install tensorflow.
The model must include its own preprocessing (it receives 224x224 RGB, 0-255).

Extras
- Sample buttons: put up to 4 MRI images in static/samples/ and restart.
- Heatmap: needs a real model built as a straight stack of layers. Use Rescaling
  layers for preprocessing, not preprocess_input inside the model.
- The page loads its libraries from a CDN, so it needs internet.
