import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))


from pathlib import Path
import pandas as pd

from src.generator import PrototypeDigitGenerator
from src.model import MLPClassifier
from src.ocr import make_sequence_image, recognize_sequence
from src.visualize import plot_sequence

def main():
    results = Path("results")
    results.mkdir(exist_ok=True)

    model = MLPClassifier.load("models/mnist_digit_classifier.npz")
    gen = PrototypeDigitGenerator.load("models/mnist_digit_generator.npz")

    target = "502319"
    images = [gen.sample(int(ch), n=1, seed=300+i)[0] for i, ch in enumerate(target)]
    seq = make_sequence_image(images, spacing=5)
    text, preds = recognize_sequence(seq, model)

    plot_sequence(seq, text, results / "sequence_ocr_demo.png")
    pd.DataFrame([{"target": target, "prediction": text, "correct": int(target == text)}]).to_csv(results / "sequence_prediction.csv", index=False)

    print("target:", target)
    print("prediction:", text)

if __name__ == "__main__":
    main()
