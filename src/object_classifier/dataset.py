"""Data loading, augmentation and splitting.

Class = folder name under data/raw/. The dataset is small enough to keep in
memory as one tensor.

data/objects.csv records which physical object each photo shows. Photos of the
same object must never be split between training and testing: the model could
then score well by remembering that object instead of learning the class.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .config import OBJECTS_CSV, RAW_DIR

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class PhotoSet:
    images: torch.Tensor    # (N, 3, S, S), values in [0, 1]
    labels: torch.Tensor    # (N,)
    objects: list[str]      # physical object shown in each photo
    files: list[str]        # path relative to data/raw
    classes: list[str]


def load_image(path: Path, size: int) -> torch.Tensor:
    """Centre-crop to a square and resize.

    Cropping (not squashing or padding) matters: only some classes have
    landscape photos, so visible orientation would give away the label.
    """
    with Image.open(path) as im:
        im.draft("RGB", (size * 4, size * 4))  # fast JPEG decoding
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, (size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255


def load_photos(size: int, data_dir: Path = RAW_DIR, objects_csv: Path = OBJECTS_CSV) -> PhotoSet:
    data_dir = Path(data_dir)
    with open(objects_csv, newline="", encoding="utf-8") as f:
        object_of = {row["file"]: row["object"] for row in csv.DictReader(f)}

    by_class = {}
    for folder in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if paths:
            by_class[folder.name] = paths
    if not by_class:
        raise RuntimeError(f"No images found in {data_dir}")

    classes = list(by_class)
    paths = [p for c in classes for p in by_class[c]]
    files = [p.relative_to(data_dir).as_posix() for p in paths]
    missing = [f for f in files if f not in object_of]
    if missing:
        raise RuntimeError(f"{len(missing)} photos are not listed in {objects_csv}, e.g. {missing[0]}. "
                           "Add a row for each, giving photos of the same object the same name.")
    return PhotoSet(
        images=torch.stack([load_image(p, size) for p in paths]),
        labels=torch.tensor([i for i, c in enumerate(classes) for _ in by_class[c]]),
        objects=[object_of[f] for f in files],
        files=files,
        classes=classes,
    )


def leave_one_object_out(objects: list[str]):
    """Yield (train_idx, test_idx), holding out all photos of one object each time."""
    for held_out in sorted(set(objects)):
        test = [i for i, o in enumerate(objects) if o == held_out]
        train = [i for i, o in enumerate(objects) if o != held_out]
        yield train, test


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random flip, rotation, zoom, shift and lighting, different for each image."""
    n = x.shape[0]
    angle = (torch.rand(n) * 2 - 1) * math.radians(25)
    scale = 1 + (torch.rand(n) * 2 - 1) * 0.15
    flip = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    shift = (torch.rand(n, 2) * 2 - 1) * 0.1
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([
        torch.stack([cos * flip, -sin, shift[:, 0]], 1),
        torch.stack([sin * flip, cos, shift[:, 1]], 1),
    ], 1).to(x.device)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    contrast = (1 + (torch.rand(n, 1, 1, 1) * 2 - 1) * 0.2).to(x.device)
    gain = (1 + (torch.rand(n, 3, 1, 1) * 2 - 1) * 0.1).to(x.device)       # white balance
    bright = ((torch.rand(n, 1, 1, 1) * 2 - 1) * 0.1).to(x.device)
    mean = x.mean((1, 2, 3), keepdim=True)
    return (((x - mean) * contrast + mean) * gain + bright).clamp(0, 1)


def batches(n: int, batch_size: int):
    """Shuffled, evenly sized index batches (BatchNorm fails on a batch of one)."""
    return torch.randperm(n).tensor_split(max(1, math.ceil(n / batch_size)))
