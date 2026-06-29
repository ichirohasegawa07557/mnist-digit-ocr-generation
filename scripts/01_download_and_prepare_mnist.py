import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))


from pathlib import Path
from src.mnist import load_mnist, save_processed, make_small_subset
from src.visualize import plot_digit_grid

def main():
    raw_dir = Path("data/raw")
    processed = Path("data/processed")
    results = Path("results")
    processed.mkdir(parents=True, exist_ok=True)
    results.mkdir(exist_ok=True)

    train_X, train_y, test_X, test_y = load_mnist(raw_dir, download=True)

    # Subset keeps training fast on laptops while still using real MNIST.
    train_X, train_y, test_X, test_y = make_small_subset(
        train_X, train_y, test_X, test_y,
        n_train=12000,
        n_test=2000,
        seed=42,
    )

    save_processed(processed / "mnist_dataset.npz", train_X, train_y, test_X, test_y)
    plot_digit_grid(train_X, train_y, results / "mnist_sample_grid.png", title="Real MNIST training samples")
    print("MNIST prepared:", train_X.shape, test_X.shape)

if __name__ == "__main__":
    main()
