# Methodology

## Dataset

This version uses the real MNIST IDX dataset.

The four IDX gzip files are downloaded into `data/raw/`:

```text
train-images-idx3-ubyte.gz
train-labels-idx1-ubyte.gz
t10k-images-idx3-ubyte.gz
t10k-labels-idx1-ubyte.gz
```

## Classifier

The classifier is a NumPy MLP:

```text
784 input pixels
→ ReLU hidden layer
→ softmax digit class
```

## Generator

The generator uses class prototypes and SVD/PCA-like variation directions to synthesize MNIST-like digit samples.

## Sequence OCR

The sequence OCR module uses:

```text
thresholding
column projection
segmentation
resize to 28x28
classification
```
