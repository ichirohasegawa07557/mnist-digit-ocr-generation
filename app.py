from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.model import MLPClassifier
from src.ocr import recognize_sequence

st.set_page_config(page_title="MNIST Digit OCR Generation", layout="wide")
st.title("MNIST Digit OCR Generation")

st.write("Real MNIST OCR classifier, digit generator, sequence segmentation, and recognition viewer.")

if not Path("models/mnist_digit_classifier.npz").exists():
    st.warning("Run `python scripts/run_all.py` first.")
    st.stop()

model = MLPClassifier.load("models/mnist_digit_classifier.npz")

for img in [
    "mnist_sample_grid.png",
    "training_curve.png",
    "confusion_matrix.png",
    "generated_digits.png",
    "sequence_ocr_demo.png",
]:
    p = Path("results") / img
    if p.exists():
        st.subheader(img)
        st.image(str(p), use_container_width=True)

metrics = Path("results/metrics.csv")
if metrics.exists():
    st.header("Metrics")
    st.dataframe(pd.read_csv(metrics), use_container_width=True)

st.header("Upload a digit or sequence image")
uploaded = st.file_uploader("Upload PNG/JPG", type=["png", "jpg", "jpeg"])
if uploaded is not None:
    img = Image.open(uploaded).convert("L")
    arr = np.asarray(img).astype(np.float32) / 255.0
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    text, preds = recognize_sequence(arr, model)
    st.image(img, caption="Uploaded image", use_container_width=True)
    st.write("Prediction:", text if text else "No segment detected.")
