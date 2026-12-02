"""Data loading.

Expects one sub-folder per class under data/raw/, e.g.
    data/raw/books/*.jpg
    data/raw/mugs/*.jpg
    data/raw/pens/*.jpg
Class names come from folder names, so adding a class = adding a folder.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import RAW_DIR, Config


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    # No Normalize(): the decoder ends in Sigmoid, so targets stay in [0, 1].
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def make_dataloaders(cfg: Config, data_dir: Path = RAW_DIR):
    """Return (train_loader, val_loader, test_loader, class_names)."""
    train_full = datasets.ImageFolder(data_dir, transform=build_transforms(cfg.image_size, True))
    eval_full = datasets.ImageFolder(data_dir, transform=build_transforms(cfg.image_size, False))
    if len(train_full) == 0:
        raise RuntimeError(f"No images found in {data_dir}")

    n = len(train_full)
    n_val = int(n * cfg.val_fraction)
    n_test = int(n * cfg.test_fraction)
    gen = torch.Generator().manual_seed(cfg.seed)
    idx = torch.randperm(n, generator=gen).tolist()
    test_idx, val_idx, train_idx = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]

    def loader(ds, indices, shuffle):
        return DataLoader(Subset(ds, indices), batch_size=cfg.batch_size,
                          shuffle=shuffle, num_workers=cfg.num_workers)

    return (
        loader(train_full, train_idx, True),
        loader(eval_full, val_idx, False),
        loader(eval_full, test_idx, False),
        train_full.classes,
    )
