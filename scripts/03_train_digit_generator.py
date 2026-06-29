import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))


from pathlib import Path

from src.mnist import load_processed
from src.generator import PrototypeDigitGenerator
from src.visualize import plot_generated_digits

def main():
    models = Path("models")
    results = Path("results")
    models.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    train_X, train_y, test_X, test_y = load_processed("data/processed/mnist_dataset.npz")
    gen = PrototypeDigitGenerator(image_size=28, n_components=10)
    gen.fit(train_X, train_y)
    gen.save(models / "mnist_digit_generator.npz")
    plot_generated_digits(gen, results / "generated_digits.png")
    print("digit generator saved.")

if __name__ == "__main__":
    main()
