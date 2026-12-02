# Simple Object Classifier

Classifies photos of everyday objects (books, mugs, pens, ...) using a **convolutional autoencoder**.

## Approach

1. **Stage 1: Autoencoder pre-training (unsupervised).** An encoder compresses each image into a small latent vector, and a decoder rebuilds the image from it. Training minimizes reconstruction error (MSE), so the encoder learns useful visual features without labels.
2. **Stage 2: Classification (supervised).** The trained encoder is reused and a small MLP head is added on top. The head is trained on labeled images. The encoder can stay frozen or be fine-tuned.

```
image (3x64x64) ─► Encoder ─► latent (128) ─► Decoder ─► reconstruction   [stage 1]
                                   │
                                   └──► MLP head ─► class logits           [stage 2]
```

## Project structure

```
simple_object_classifier/
├── data/
│   ├── raw/              # your images, one folder per class (not committed to git)
│   │   ├── books/
│   │   ├── mugs/
│   │   └── pens/
│   └── processed/        # any cached / resized data
├── models/               # saved checkpoints (.pt), not committed
├── notebooks/            # exploration & visualization
├── outputs/
│   ├── figures/          # reconstructions, confusion matrices, latent plots
│   └── logs/             # training logs
├── src/object_classifier/
│   ├── config.py         # paths + hyperparameters
│   ├── dataset.py        # ImageFolder loading, transforms, train/val/test split
│   ├── model.py          # Encoder, Decoder, Autoencoder, Classifier
│   └── utils.py          # seeding, device selection, checkpoints
├── tests/                # shape tests (no images needed)
├── requirements.txt
└── pyproject.toml
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

For GPU support, install PyTorch with the command for your CUDA version from https://pytorch.org/get-started/locally/.

## Adding data

Put images into `data/raw/<class_name>/`. Class names come from the folder names, so to add a class (e.g. `phones`), create `data/raw/phones/` and fill it. Any common format works (`.jpg`, `.png`, ...). Images are resized to 64x64 by default (`image_size` in `config.py`).

Aim for a roughly balanced number of images per class, ideally 50+ each.

## Running tests

```powershell
pytest
```

## Roadmap

- [x] Project scaffold, model architecture, data loader
- [ ] Collect images for each class
- [ ] Train the autoencoder and check reconstructions
- [ ] Train the classifier head on the encoder
- [ ] Evaluate: accuracy, confusion matrix, t-SNE/PCA of the latent space
- [ ] Compare frozen vs. fine-tuned encoder
