"""Split, augmentation and freezing checks that run without real images."""

import torch

from object_classifier.dataset import augment, batches, leave_one_object_out
from object_classifier.model import Autoencoder, Classifier


def test_objects_never_shared_between_train_and_test():
    objects = ["a", "a", "b", "c", "b", "c"]
    tested = []
    for train, test in leave_one_object_out(objects):
        assert not {objects[i] for i in train} & {objects[i] for i in test}
        assert sorted(train + test) == list(range(6))
        tested += test
    assert sorted(tested) == list(range(6))


def test_augment_keeps_shape_and_range():
    x = torch.rand(5, 3, 64, 64)
    out = augment(x)
    assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1


def test_no_batch_of_one():
    got = batches(97, 32)
    assert min(len(b) for b in got) > 1
    assert sorted(torch.cat(got).tolist()) == list(range(97))


def test_frozen_encoder_does_not_change_in_training():
    clf = Classifier(Autoencoder().encoder, num_classes=4, freeze_encoder=True)
    before = {k: v.clone() for k, v in clf.encoder.state_dict().items()}
    clf.train()
    clf(torch.rand(4, 3, 64, 64)).sum().backward()
    assert all(torch.equal(v, before[k]) for k, v in clf.encoder.state_dict().items())
