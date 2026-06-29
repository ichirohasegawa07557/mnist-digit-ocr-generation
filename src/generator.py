from __future__ import annotations

from pathlib import Path
import numpy as np


class PrototypeDigitGenerator:
    def __init__(self, image_size=28, n_components=10):
        self.image_size = image_size
        self.n_components = n_components
        self.means = {}
        self.components = {}
        self.scales = {}

    def fit(self, X, y):
        Xf = X.reshape(len(X), -1).astype(np.float32)
        for digit in range(10):
            Xi = Xf[y == digit]
            mean = Xi.mean(axis=0)
            centered = Xi - mean
            U, S, Vt = np.linalg.svd(centered, full_matrices=False)
            k = min(self.n_components, Vt.shape[0])
            self.means[digit] = mean
            self.components[digit] = Vt[:k]
            self.scales[digit] = S[:k] / max(np.sqrt(len(Xi) - 1), 1)
        return self

    def sample(self, digit: int, n: int = 1, seed: int = 0, style_scale: float = 0.8):
        rng = np.random.default_rng(seed)
        mean = self.means[int(digit)]
        comp = self.components[int(digit)]
        scale = self.scales[int(digit)]
        out = []
        for _ in range(n):
            z = rng.normal(0, style_scale, size=len(scale)) * scale
            img = np.clip(mean + z @ comp, 0, 1)
            out.append(img.reshape(self.image_size, self.image_size))
        return np.stack(out).astype(np.float32)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"image_size": self.image_size, "n_components": self.n_components}
        for d in range(10):
            payload[f"mean_{d}"] = self.means[d]
            payload[f"components_{d}"] = self.components[d]
            payload[f"scales_{d}"] = self.scales[d]
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        gen = cls(int(z["image_size"]), int(z["n_components"]))
        for d in range(10):
            gen.means[d] = z[f"mean_{d}"]
            gen.components[d] = z[f"components_{d}"]
            gen.scales[d] = z[f"scales_{d}"]
        return gen
