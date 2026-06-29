import gzip
import struct
from pathlib import Path

import numpy as np

from src.mnist import parse_idx_images_gz, parse_idx_labels_gz
from src.model import MLPClassifier
from src.generator import PrototypeDigitGenerator
from src.ocr import make_sequence_image, segment_sequence_image, recognize_sequence


def write_fake_images(path):
    data = np.arange(2 * 28 * 28, dtype=np.uint8)
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">IIII", 2051, 2, 28, 28))
        f.write(data.tobytes())


def write_fake_labels(path):
    labels = np.array([3, 7], dtype=np.uint8)
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">II", 2049, 2))
        f.write(labels.tobytes())


def test_idx_parsers(tmp_path):
    img_path = tmp_path / "images.gz"
    label_path = tmp_path / "labels.gz"
    write_fake_images(img_path)
    write_fake_labels(label_path)
    X = parse_idx_images_gz(img_path)
    y = parse_idx_labels_gz(label_path)
    assert X.shape == (2, 28, 28)
    assert y.tolist() == [3, 7]


def test_model_forward_predict():
    X = np.random.rand(20, 28, 28).astype(np.float32)
    y = np.arange(20) % 10
    model = MLPClassifier(hidden_dim=16, seed=0)
    model.fit(X, y, epochs=1, lr=0.05, batch_size=8)
    pred = model.predict(X)
    assert pred.shape == y.shape


def test_generator_samples():
    X = np.random.rand(40, 28, 28).astype(np.float32)
    y = np.repeat(np.arange(10), 4)
    gen = PrototypeDigitGenerator(n_components=2)
    gen.fit(X, y)
    imgs = gen.sample(3, n=2)
    assert imgs.shape == (2, 28, 28)


def test_sequence_segmentation():
    X = np.random.rand(3, 28, 28).astype(np.float32)
    seq = make_sequence_image([X[0], X[1], X[2]], spacing=4)
    segs = segment_sequence_image(seq)
    assert len(segs) >= 1


def test_sequence_recognition_runs():
    X = np.random.rand(40, 28, 28).astype(np.float32)
    y = np.repeat(np.arange(10), 4)
    model = MLPClassifier(hidden_dim=16, seed=0)
    model.fit(X, y, epochs=1, lr=0.05, batch_size=8)
    seq = make_sequence_image([X[0], X[1]], spacing=4)
    text, preds = recognize_sequence(seq, model)
    assert isinstance(text, str)
    assert isinstance(preds, list)
