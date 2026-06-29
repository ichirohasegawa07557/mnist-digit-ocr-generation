from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def savefig(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close()


def plot_digit_grid(X, y, path, title="MNIST samples", n=25):
    plt.figure(figsize=(7, 7))
    for i in range(min(n, len(X))):
        plt.subplot(5, 5, i + 1)
        plt.imshow(X[i], cmap="gray")
        plt.title(f"label={int(y[i])}", fontsize=8)
        plt.axis("off")
    plt.suptitle(title)
    savefig(path)


def plot_training_curve(history, path):
    plt.figure(figsize=(8, 5))
    plt.plot(history["loss"], label="loss")
    plt.plot(history["accuracy"], label="accuracy")
    plt.xlabel("epoch")
    plt.title("Training curve")
    plt.grid(True, linestyle="--", linewidth=0.4)
    plt.legend()
    savefig(path)


def plot_confusion_matrix(cm, path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(label="count")
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title("Confusion matrix")
    savefig(path)


def plot_generated_digits(generator, path):
    plt.figure(figsize=(10, 5))
    idx = 1
    for d in range(10):
        imgs = generator.sample(d, n=5, seed=100 + d)
        for img in imgs:
            plt.subplot(10, 5, idx)
            plt.imshow(img, cmap="gray")
            plt.axis("off")
            idx += 1
    plt.suptitle("Generated MNIST-like digits")
    savefig(path)


def plot_sequence(seq, text, path):
    plt.figure(figsize=(9, 3))
    plt.imshow(seq, cmap="gray")
    plt.axis("off")
    plt.title(f"Recognized sequence: {text}")
    savefig(path)
