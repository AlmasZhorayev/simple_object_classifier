"""Train on all photos and save the model.

    python -m object_classifier.train

This says nothing about accuracy; use object_classifier.evaluate for that.
"""

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from .config import FIGURES_DIR, MODELS_DIR, Config
from .dataset import augment, batches, load_photos
from .model import Autoencoder, Classifier
from .utils import get_device, save_checkpoint, set_seed


def new_autoencoder(cfg: Config) -> Autoencoder:
    return Autoencoder(cfg.in_channels, cfg.base_channels, cfg.latent_dim, cfg.image_size)


def train_autoencoder(images: torch.Tensor, cfg: Config) -> Autoencoder:
    """Stage 1: learn to rebuild images. No labels involved."""
    model = new_autoencoder(cfg).to(images.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.ae_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.ae_epochs)
    model.train()
    for _ in range(cfg.ae_epochs):
        for idx in batches(len(images), cfg.batch_size):
            x = augment(images[idx])
            loss = F.mse_loss(model(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model.eval()


def train_classifier(encoder, images: torch.Tensor, labels: torch.Tensor, num_classes: int,
                     cfg: Config, freeze: bool, pretrained: bool = True) -> Classifier:
    """Stage 2: learn the labels on top of the encoder."""
    model = Classifier(encoder, num_classes, cfg.latent_dim, freeze_encoder=freeze).to(images.device)
    groups = [{"params": model.head.parameters(), "lr": cfg.clf_lr}]
    if not freeze:
        scale = cfg.finetune_lr_scale if pretrained else 1.0
        groups.append({"params": model.encoder.parameters(), "lr": cfg.clf_lr * scale})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    counts = torch.bincount(labels, minlength=num_classes).clamp(min=1)
    weight = len(labels) / (num_classes * counts.float())  # rarer classes count more
    model.train()
    for _ in range(cfg.clf_epochs):
        for idx in batches(len(images), cfg.batch_size):
            loss = F.cross_entropy(model(augment(images[idx])), labels[idx], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)
    device = get_device()
    data = load_photos(cfg.image_size)
    images, labels = data.images.to(device), data.labels.to(device)
    print(f"{len(images)} photos, {len(set(data.objects))} objects, classes: {data.classes}")

    ae = train_autoencoder(images, cfg)
    with torch.no_grad():
        rebuilt = ae(images)
    print(f"reconstruction MSE: {F.mse_loss(rebuilt, images).item():.4f}")
    pick = torch.linspace(0, len(images) - 1, 12).long()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat([images[pick], rebuilt[pick]]), FIGURES_DIR / "reconstructions.png", nrow=12)

    clf = train_classifier(ae.encoder, images, labels, len(data.classes), cfg, freeze=False)
    save_checkpoint({"model": clf.state_dict(), "classes": data.classes, "config": vars(cfg)},
                    MODELS_DIR / "classifier.pt")
    print(f"saved {MODELS_DIR / 'classifier.pt'}")


if __name__ == "__main__":
    main()
