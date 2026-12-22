"""Central place for paths and hyperparameters."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OBJECTS_CSV = DATA_DIR / "objects.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = OUTPUTS_DIR / "logs"


@dataclass
class Config:
    # Data
    image_size: int = 64          # images are cropped square, then resized
    in_channels: int = 3          # RGB

    # Model (kept small: the dataset is ~100 photos)
    latent_dim: int = 64
    base_channels: int = 16

    # Autoencoder pre-training (stage 1)
    ae_epochs: int = 150
    ae_lr: float = 2e-3

    # Classifier training (stage 2)
    clf_epochs: int = 60
    clf_lr: float = 1e-3
    finetune_lr_scale: float = 0.1  # pre-trained encoder learns slower than the head

    # General
    batch_size: int = 32
    seed: int = 42
