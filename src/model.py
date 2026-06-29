from __future__ import annotations

from pathlib import Path
import numpy as np


def one_hot(y, n_classes=10):
    out = np.zeros((len(y), n_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


class MLPClassifier:
    def __init__(self, input_dim=784, hidden_dim=128, n_classes=10, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.05, size=(input_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0, 0.05, size=(hidden_dim, n_classes)).astype(np.float32)
        self.b2 = np.zeros(n_classes, dtype=np.float32)

    def forward(self, X):
        X = X.reshape(len(X), -1).astype(np.float32)
        z1 = X @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        logits = h @ self.W2 + self.b2
        probs = softmax(logits)
        return X, z1, h, probs

    def fit(self, X, y, epochs=18, lr=0.18, batch_size=128, seed=0):
        X = X.reshape(len(X), -1).astype(np.float32)
        y = y.astype(np.int64)
        Y = one_hot(y)
        rng = np.random.default_rng(seed)
        history = {"loss": [], "accuracy": []}

        for epoch in range(epochs):
            idx = rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                batch = idx[start:start + batch_size]
                xb = X[batch]
                yb = Y[batch]

                Xb, z1, h, probs = self.forward(xb)
                grad_logits = (probs - yb) / len(batch)

                dW2 = h.T @ grad_logits
                db2 = grad_logits.sum(axis=0)
                dh = grad_logits @ self.W2.T
                dz1 = dh * (z1 > 0)
                dW1 = Xb.T @ dz1
                db1 = dz1.sum(axis=0)

                self.W2 -= lr * dW2
                self.b2 -= lr * db2
                self.W1 -= lr * dW1
                self.b1 -= lr * db1

            _, _, _, p = self.forward(X)
            loss = -np.log(p[np.arange(len(y)), y] + 1e-8).mean()
            acc = (p.argmax(axis=1) == y).mean()
            history["loss"].append(float(loss))
            history["accuracy"].append(float(acc))
            print(f"epoch={epoch+1:02d} loss={loss:.4f} acc={acc:.4f}")

        return history

    def predict_proba(self, X):
        return self.forward(X)[-1]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        model = cls(input_dim=z["W1"].shape[0], hidden_dim=z["W1"].shape[1], n_classes=z["W2"].shape[1])
        model.W1 = z["W1"]
        model.b1 = z["b1"]
        model.W2 = z["W2"]
        model.b2 = z["b2"]
        return model


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def confusion_matrix(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm
