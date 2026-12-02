"""Shape checks that run without any real images."""

import torch

from object_classifier.model import Autoencoder, Classifier


def test_autoencoder_reconstructs_same_shape():
    model = Autoencoder(image_size=64, latent_dim=128)
    x = torch.rand(4, 3, 64, 64)
    out = model(x)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1


def test_encoder_latent_shape():
    model = Autoencoder(image_size=64, latent_dim=32)
    z = model.encoder(torch.rand(2, 3, 64, 64))
    assert z.shape == (2, 32)


def test_classifier_logits_and_frozen_encoder():
    ae = Autoencoder(image_size=64, latent_dim=128)
    clf = Classifier(ae.encoder, num_classes=3, latent_dim=128, freeze_encoder=True)
    logits = clf(torch.rand(5, 3, 64, 64))
    assert logits.shape == (5, 3)
    assert all(not p.requires_grad for p in clf.encoder.parameters())
