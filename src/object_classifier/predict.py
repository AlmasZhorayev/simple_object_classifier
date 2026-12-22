"""Classify new photos.

    python -m object_classifier.predict path/to/photo.jpg [more.jpg ...]
"""

import argparse

import torch

from .config import MODELS_DIR, Config
from .dataset import load_image
from .model import Classifier
from .train import new_autoencoder
from .utils import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Classify photos with the trained model")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()

    ckpt = load_checkpoint(MODELS_DIR / "classifier.pt")
    cfg = Config(**ckpt["config"])
    model = Classifier(new_autoencoder(cfg).encoder, len(ckpt["classes"]), cfg.latent_dim)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for path in args.images:
        with torch.no_grad():
            probs = model(load_image(path, cfg.image_size)[None]).softmax(1)[0]
        ranked = sorted(zip(ckpt["classes"], probs.tolist()), key=lambda t: -t[1])
        print(path, "->", ", ".join(f"{c} {p:.0%}" for c, p in ranked))


if __name__ == "__main__":
    main()
