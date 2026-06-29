from __future__ import annotations

from pathlib import Path
import gzip
import struct
import urllib.request

import numpy as np


MNIST_URLS = {
    "train_images": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}

MNIST_FILENAMES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def download_file(url: str, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, path)
    return path


def download_mnist(raw_dir: str | Path = "data/raw"):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, url in MNIST_URLS.items():
        path = raw_dir / MNIST_FILENAMES[key]
        paths[key] = download_file(url, path)
    return paths


def parse_idx_images_gz(path: str | Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid image magic number: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    images = data.reshape(n, rows, cols).astype(np.float32) / 255.0
    return images


def parse_idx_labels_gz(path: str | Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid label magic number: {magic}")
        labels = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    if len(labels) != n:
        raise ValueError("Label count mismatch")
    return labels


def load_mnist(raw_dir: str | Path = "data/raw", download: bool = True):
    raw_dir = Path(raw_dir)
    if download:
        download_mnist(raw_dir)

    train_X = parse_idx_images_gz(raw_dir / MNIST_FILENAMES["train_images"])
    train_y = parse_idx_labels_gz(raw_dir / MNIST_FILENAMES["train_labels"])
    test_X = parse_idx_images_gz(raw_dir / MNIST_FILENAMES["test_images"])
    test_y = parse_idx_labels_gz(raw_dir / MNIST_FILENAMES["test_labels"])
    return train_X, train_y, test_X, test_y


def save_processed(path: str | Path, train_X, train_y, test_X, test_y):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train_X=train_X, train_y=train_y, test_X=test_X, test_y=test_y)


def load_processed(path: str | Path):
    z = np.load(path)
    return z["train_X"], z["train_y"], z["test_X"], z["test_y"]


def make_small_subset(train_X, train_y, test_X, test_y, n_train=12000, n_test=2000, seed=42):
    rng = np.random.default_rng(seed)
    tr = rng.permutation(len(train_y))[:n_train]
    te = rng.permutation(len(test_y))[:n_test]
    return train_X[tr], train_y[tr], test_X[te], test_y[te]
