from __future__ import annotations

import numpy as np
from PIL import Image


def normalize_image(arr, image_size=28):
    arr = arr.astype(np.float32)
    if arr.max() > 1:
        arr = arr / 255.0
    arr = np.clip(arr, 0, 1)
    img = Image.fromarray((arr * 255).astype(np.uint8)).convert("L")
    img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
    return np.asarray(img).astype(np.float32) / 255.0


def make_sequence_image(images, spacing=5):
    h, w = images[0].shape
    canvas = np.zeros((h, len(images) * w + (len(images) - 1) * spacing), dtype=np.float32)
    x = 0
    for img in images:
        canvas[:, x:x + w] = np.maximum(canvas[:, x:x + w], img)
        x += w + spacing
    return canvas


def segment_sequence_image(seq, threshold=0.08, min_width=3, image_size=28):
    if seq.max() > 1:
        seq = seq / 255.0
    active = (seq > threshold).sum(axis=0) > 0
    segments = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        if (not flag or i == len(active) - 1) and start is not None:
            end = i if not flag else i + 1
            if end - start >= min_width:
                segments.append(normalize_image(seq[:, start:end], image_size))
            start = None
    return segments


def recognize_sequence(seq, model):
    segments = segment_sequence_image(seq)
    if not segments:
        return "", []
    X = np.stack(segments)
    pred = model.predict(X).tolist()
    return "".join(map(str, pred)), pred
