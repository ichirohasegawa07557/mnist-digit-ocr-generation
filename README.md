# MNIST Digit OCR Generation

A GitHub-ready project for handwritten digit recognition and generation using the real MNIST dataset.

This is the real-data version of the handwritten digit OCR project.  
It downloads the official MNIST IDX files, trains a NumPy neural-network classifier, evaluates OCR accuracy, visualizes predictions, and generates digit-like samples from learned class prototypes.

## Pipeline

```text
download real MNIST IDX files
→ parse images and labels
→ normalize 28x28 handwritten digit images
→ train NumPy MLP classifier
→ evaluate accuracy and confusion matrix
→ build prototype/PCA-style digit generator
→ create a multi-digit sequence
→ segment and recognize the sequence
→ view results in Streamlit
```

## Why this project is useful

This project shows the full OCR workflow on a real benchmark dataset:

- real MNIST download and parsing,
- data preprocessing,
- classifier training from scratch using NumPy,
- model evaluation,
- digit generation,
- sequence OCR,
- result visualization,
- reproducible GitHub project structure.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run tests

```bash
python -m pytest -q
```

Expected:

```text
7 passed
```

## Run full MNIST pipeline

```bash
python scripts/run_all.py
```

The first run downloads MNIST files into:

```text
data/raw/
```

Then it creates processed arrays and result files.

## Run Streamlit viewer

```bash
streamlit run app.py
```

## Outputs

```text
data/raw/train-images-idx3-ubyte.gz
data/raw/train-labels-idx1-ubyte.gz
data/raw/t10k-images-idx3-ubyte.gz
data/raw/t10k-labels-idx1-ubyte.gz

data/processed/mnist_dataset.npz
models/mnist_digit_classifier.npz
models/mnist_digit_generator.npz

results/mnist_sample_grid.png
results/training_curve.png
results/confusion_matrix.png
results/generated_digits.png
results/sequence_ocr_demo.png
results/metrics.csv
results/sequence_prediction.csv
```

## Visual Results

After running `python scripts/run_all.py`, these images appear in the README on GitHub.

### 1. Real MNIST samples

![MNIST sample grid](results/mnist_sample_grid.png)

### 2. Training curve

![Training curve](results/training_curve.png)

### 3. Confusion matrix

![Confusion matrix](results/confusion_matrix.png)

### 4. Generated digit samples

![Generated digits](results/generated_digits.png)

### 5. Sequence OCR demo

![Sequence OCR demo](results/sequence_ocr_demo.png)

## Suggested GitHub repository name

```text
mnist-digit-ocr-generation
```

## Suggested description

```text
Real MNIST handwritten digit OCR and generation using NumPy, IDX loading, sequence segmentation, and prototype-based synthesis.
```

## Notes

- The full MNIST dataset is downloaded at runtime and is not committed to Git.
- The classifier is intentionally implemented in NumPy for clarity.
- This is not a production OCR engine; it is a transparent research/portfolio implementation of the OCR pipeline.
