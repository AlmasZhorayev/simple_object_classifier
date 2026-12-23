# Simple Object Classifier

Classifies photos of everyday objects (books, glasses, mugs, shoes) using a **convolutional autoencoder**.

## Approach

1. **Autoencoder pre-training (unsupervised):** An encoder compresses each image into a small latent vector, and a decoder rebuilds the image from it. Training minimizes reconstruction error (MSE), so the encoder learns useful visual features without labels.
2. **Classification (supervised):** The trained encoder is reused and a small MLP head is added on top. The head is trained on labeled images. The encoder can stay frozen or be fine-tuned.

```
image (3x64x64) ─► Encoder ─► latent (64) ─► Decoder ─► reconstruction   [stage 1]
                                   │
                                   └──► MLP head ─► class logits           [stage 2]
```

## Project structure

```
simple_object_classifier/
├── data/
│   ├── raw/              
│   │   ├── books/
│   │   ├── glasses/
│   │   ├── mugs/
│   │   └── shoes/
│   ├── objects.csv       # maps photos to objects
│   └── processed/        # cached data
├── models/               # saved checkpoints (.pt)
├── notebooks/            
├── outputs/
│   ├── figures/          
│   └── logs/             # training logs
├── src/object_classifier/
│   ├── config.py         # paths + hyperparameters
│   ├── dataset.py        # loading, augmentation, leave-one-object-out split
│   ├── model.py          # Encoder, Decoder, Autoencoder, Classifier
│   ├── train.py          # trains on all photos, saves models/classifier.pt
│   ├── evaluate.py       # accuracy on unseen objects, against baselines
│   ├── predict.py        # classify new photos
│   └── utils.py          # seeding, device selection, checkpoints
├── tests/                # checks (no images needed)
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

## Usage

```powershell
python -m object_classifier.evaluate              # how good is it? (several minutes on a CPU)
python -m object_classifier.evaluate --baselines  # simple baselines only (seconds)
python -m object_classifier.train                 # train on everything and save
python -m object_classifier.predict photo.jpg     # classify a new photo
```

## Results [so far]

102 (books 26, glasses 32, mugs 21, shoes 23) photos of 19 unique objects. Each test holds out every photo of one object, so the model is scored on objects it has never seen. Network scores are averaged over 3 seeds.

| Method | Accuracy |
|---|---|
| Always guess the largest class | 31% |
| Same network without autoencoder pre-training | 61% |
| Autoencoder, encoder fine-tuned | 66% |
| Autoencoder, encoder frozen | 68% |
| **Corner colours only (no object needed)** | **72%** |
| Logistic regression on raw pixels | 76% |

The average colour of the four image corners predicts the class better than the network does. This is likely because I photographed each class one after another, resulting in some background and lighting variance. [**To be improved...**]

A random photo split gives higher network scores (75-78%) because photos of the same object land in both training and test sets.

## Adding data

1. Put images into `data/raw/<class_name>/` (`.jpg`, `.png`, `.webp`, `.bmp`, `.tiff`; not `.heic`). A new folder is a new class.
2. Add one row per photo to `data/objects.csv`, giving photos of the same physical object the same name.


## Running tests

```powershell
pytest
```
