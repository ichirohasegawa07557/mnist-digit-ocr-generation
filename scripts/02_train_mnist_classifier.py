import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))


from pathlib import Path
import pandas as pd

from src.mnist import load_processed
from src.model import MLPClassifier, accuracy, confusion_matrix
from src.visualize import plot_training_curve, plot_confusion_matrix

def main():
    models = Path("models")
    results = Path("results")
    models.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    train_X, train_y, test_X, test_y = load_processed("data/processed/mnist_dataset.npz")

    model = MLPClassifier(input_dim=28*28, hidden_dim=128, seed=0)
    history = model.fit(train_X, train_y, epochs=18, lr=0.18, batch_size=128, seed=1)

    pred = model.predict(test_X)
    acc = accuracy(test_y, pred)
    cm = confusion_matrix(test_y, pred)

    model.save(models / "mnist_digit_classifier.npz")
    plot_training_curve(history, results / "training_curve.png")
    plot_confusion_matrix(cm, results / "confusion_matrix.png")

    pd.DataFrame([{"test_accuracy": acc, "n_train": len(train_y), "n_test": len(test_y)}]).to_csv(results / "metrics.csv", index=False)
    print("test_accuracy:", acc)

if __name__ == "__main__":
    main()
