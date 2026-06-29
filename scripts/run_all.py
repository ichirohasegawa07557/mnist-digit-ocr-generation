import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))


import subprocess
import sys

def run(cmd):
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

def main():
    py = sys.executable
    run([py, "scripts/01_download_and_prepare_mnist.py"])
    run([py, "scripts/02_train_mnist_classifier.py"])
    run([py, "scripts/03_train_digit_generator.py"])
    run([py, "scripts/04_sequence_ocr_demo.py"])
    print("Done. Results saved in results/.")

if __name__ == "__main__":
    main()
