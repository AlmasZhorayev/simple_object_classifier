"""Convolutional autoencoder and a classifier that reuses its encoder.

Plan:
  1. Train the Autoencoder to reconstruct images (unsupervised, MSE loss).
  2. Take its Encoder, attach a small classification head, and train on labels.
"""

import torch
from torch import nn


def _down(in_ch: int, out_ch: int) -> nn.Sequential:
    """Conv block that halves spatial size."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def _up(in_ch: int, out_ch: int) -> nn.Sequential:
    """Transposed-conv block that doubles spatial size."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32,
                 latent_dim: int = 128, image_size: int = 64):
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            _down(in_channels, c),     # /2
            _down(c, c * 2),           # /4
            _down(c * 2, c * 4),       # /8
        )
        self.feat_shape = (c * 4, image_size // 8, image_size // 8)
        flat = c * 4 * (image_size // 8) ** 2
        self.fc = nn.Linear(flat, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.flatten(self.features(x), 1))


class Decoder(nn.Module):
    def __init__(self, out_channels: int = 3, base_channels: int = 32,
                 latent_dim: int = 128, image_size: int = 64):
        super().__init__()
        c = base_channels
        self.feat_shape = (c * 4, image_size // 8, image_size // 8)
        flat = c * 4 * (image_size // 8) ** 2
        self.fc = nn.Linear(latent_dim, flat)
        self.deconv = nn.Sequential(
            _up(c * 4, c * 2),         # x2
            _up(c * 2, c),             # x4
            nn.ConvTranspose2d(c, out_channels, kernel_size=4, stride=2, padding=1),  # x8
            nn.Sigmoid(),              # pixel values in [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, *self.feat_shape)
        return self.deconv(x)


class Autoencoder(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32,
                 latent_dim: int = 128, image_size: int = 64):
        super().__init__()
        if image_size % 8 != 0:
            raise ValueError("image_size must be divisible by 8")
        self.encoder = Encoder(in_channels, base_channels, latent_dim, image_size)
        self.decoder = Decoder(in_channels, base_channels, latent_dim, image_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class Classifier(nn.Module):
    """Encoder (ideally pre-trained) + small MLP head."""

    def __init__(self, encoder: Encoder, num_classes: int, latent_dim: int = 128,
                 freeze_encoder: bool = True, dropout: float = 0.3):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(
            nn.BatchNorm1d(latent_dim),  # latent values have arbitrary scale
            nn.Linear(latent_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()  # otherwise BatchNorm statistics keep changing
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))
