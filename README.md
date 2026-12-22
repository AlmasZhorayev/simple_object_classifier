# Simple Object Classifier

Classifies photos of everyday objects (books, glasses, mugs, shoes) using a **convolutional autoencoder**.

## Approach

1. **Stage 1: Autoencoder pre-training (unsupervised).** An encoder compresses each image into a small latent vector, and a decoder rebuilds the image from it. Training minimizes reconstruction error (MSE), so the encoder learns useful visual features without labels.
2. **Stage 2: Classification (supervised).** The trained encoder is reused and a small MLP head is added on top. The head is trained on labeled images. The encoder can stay frozen or be fine-tuned.

```
image (3x64x64) ─► Encoder ─► latent (64) ─► Decoder ─► reconstruction   [stage 1]
                                   │
                                   └──► MLP head ─► class logits           [stage 2]
```

## Project structure

```
simple_object_classifier/
├── data/
│   ├── raw/              # your images, one folder per class (not committed to git)
│   │   ├── books/
│   │   ├── glasses/
│   │   ├── mugs/
│   │   └── shoes/
│   ├── objects.csv       # which physical object each photo shows
│   └── processed/        # any cached / resized data
├── models/               # saved checkpoints (.pt), not committed
├── notebooks/            # exploration & visualization
├── outputs/
│   ├── figures/          # reconstructions, confusion matrices, latent plots
│   └── logs/             # training logs
├── src/object_classifier/
│   ├── config.py         # paths + hyperparameters
│   ├── dataset.py        # loading, augmentation, leave-one-object-out split
│   ├── model.py          # Encoder, Decoder, Autoencoder, Classifier
│   ├── train.py          # trains on all photos, saves models/classifier.pt
│   ├── evaluate.py       # accuracy on unseen objects, against baselines
│   ├── predict.py        # classify new photos
│   └── utils.py          # seeding, device selection, checkpoints
├── tests/                # checks that need no images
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

## Results so far

102 photos of 19 objects (books 26, glasses 32, mugs 21, shoes 23). Each test holds out every photo of one object, so the model is scored on objects it has never seen. Network scores are averaged over 3 seeds.

| Method | Accuracy |
|---|---|
| Always guess the largest class | 31% |
| Same network without autoencoder pre-training | 61% |
| Autoencoder, encoder fine-tuned | 66% |
| Autoencoder, encoder frozen | 68% |
| **Corner colours only (no object needed)** | **72%** |
| Logistic regression on raw pixels | 76% |

**Read these with care.** The average colour of the four image corners predicts the class better than the network does. The classes seem to have been photographed one after another, so background and lighting differ between them and give the answer away. These scores therefore do not show that the model recognizes objects. Collecting photos that break this link comes before tuning the model.

A random photo split gives higher network scores (75-78%) because photos of the same object land in both training and test sets.

## Adding data

1. Put images into `data/raw/<class_name>/` (`.jpg`, `.png`, `.webp`, `.bmp`, `.tiff`; not `.heic`). A new folder is a new class.
2. Add one row per photo to `data/objects.csv`, giving photos of the same physical object the same name.

What helps most:

- **Mix classes within a session:** photograph a book, a mug, a shoe and glasses in the same spot before moving to the next spot.
- **Vary the background and lighting** within every class.
- **More objects, not more angles:** 15 mugs with 3 photos each beat 4 mugs with 12.

After adding photos, run `evaluate --baselines`: the corner-colour score should fall towards the largest-class score.

## Running tests

```powershell
pytest
```

## Roadmap

- [x] Project scaffold, model architecture, data loader
- [x] First 102 photos
- [x] Train autoencoder and classifier, evaluate on unseen objects
- [ ] Collect photos with mixed backgrounds and more objects
- [ ] Re-evaluate, then tune the model
- [ ] Compare with a network pre-trained on a large image dataset
