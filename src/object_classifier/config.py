"""Central place for paths and hyperparameters."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = OUTPUTS_DIR / "logs"


@dataclass
class Config:
    # Data
    image_size: int = 64          # images are resized to image_size x image_size
    in_channels: int = 3          # RGB
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    num_workers: int = 0          # 0 is safest on Windows

    # Model
    latent_dim: int = 128
    base_channels: int = 32

    # Autoencoder pre-training (stage 1)
    ae_epochs: int = 50
    ae_lr: float = 1e-3

    # Classifier training (stage 2)
    clf_epochs: int = 30
    clf_lr: float = 1e-3
    freeze_encoder: bool = True   # False = fine-tune encoder too

    # General
    batch_size: int = 32
    seed: int = 42
    extra: dict = field(default_factory=dict)
