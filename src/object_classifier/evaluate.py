"""Estimate accuracy on objects the model has never seen.

    python -m object_classifier.evaluate             # hold out one object at a time
    python -m object_classifier.evaluate --random    # random photos (over-optimistic)
    python -m object_classifier.evaluate --baselines # skip the networks (seconds, not minutes)

Every fold trains from scratch, autoencoder included, without the held-out photos.
"""

import argparse
import copy
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .dataset import leave_one_object_out, load_photos
from .train import new_autoencoder, train_autoencoder, train_classifier
from .utils import set_seed

METHODS = {
    "corners": "Corner colours only (background check)",
    "pixels": "Logistic regression on raw pixels",
    "scratch": "Same network, no autoencoder",
    "frozen": "Autoencoder, encoder frozen",
    "finetuned": "Autoencoder, encoder fine-tuned",
}
BASELINES = ("corners", "pixels")
_data = {}


def corner_colours(x: torch.Tensor, size: int = 8) -> torch.Tensor:
    """Mean colour of each corner. These should NOT predict the class; if they do,
    the photos' background or lighting gives the answer away."""
    ends = (slice(0, size), slice(-size, None))
    return torch.cat([x[:, :, a, b].mean((2, 3)) for a in ends for b in ends], 1)


def _init(images, labels, num_classes):
    torch.set_num_threads(1)  # one core per fold, folds run side by side
    _data.update(x=images, y=labels, k=num_classes)


def run_fold(job):
    train, test, seed, baselines_only = job
    cfg = Config()
    x, y, k = _data["x"], _data["y"], _data["k"]
    xtr, ytr, xte = x[train], y[train], x[test]
    preds = {}

    for name, features in (("corners", corner_colours), ("pixels", lambda t: t.flatten(1))):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.01, class_weight="balanced"))
        preds[name] = lr.fit(features(xtr).numpy(), ytr.numpy()).predict(features(xte).numpy())
    if baselines_only:
        return test, seed, preds

    set_seed(seed)
    models = {"scratch": train_classifier(new_autoencoder(cfg).encoder, xtr, ytr, k, cfg,
                                          freeze=False, pretrained=False)}
    ae = train_autoencoder(xtr, cfg)
    for name, freeze in (("frozen", True), ("finetuned", False)):
        models[name] = train_classifier(copy.deepcopy(ae.encoder), xtr, ytr, k, cfg, freeze=freeze)
    with torch.no_grad():
        for name, m in models.items():
            preds[name] = m(xte).argmax(1).numpy()
    return test, seed, preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--random", action="store_true", help="split photos at random, ignoring objects")
    ap.add_argument("--baselines", action="store_true", help="only run the simple baselines")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    data = load_photos(Config().image_size)
    y, k = data.labels.numpy(), len(data.classes)
    jobs = []
    for seed in range(args.seeds):
        if args.random:
            folds = StratifiedKFold(10, shuffle=True, random_state=seed).split(y, y)
        else:
            folds = leave_one_object_out(data.objects)
        jobs += [(list(tr), list(te), seed, args.baselines) for tr, te in folds]

    shown = BASELINES if args.baselines else tuple(METHODS)
    pred = {m: np.full((args.seeds, len(y)), -1) for m in shown}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(data.images, data.labels, k)) as ex:
        for test, seed, preds in ex.map(run_fold, jobs):
            for m, p in preds.items():
                pred[m][seed, test] = p

    print("Split:", "random photos" if args.random else "unseen objects", f"| {len(y)} photos, {args.seeds} seeds")
    print(f"{'Always guess the largest class':40s} {np.bincount(y).max() / len(y):6.1%}")
    for m in shown:
        acc = (pred[m] == y).mean(1)
        print(f"{METHODS[m]:40s} {acc.mean():6.1%}  (seeds: {', '.join(f'{a:.0%}' for a in acc)})")

    if args.baselines:
        return

    for m in ("frozen", "finetuned"):
        print(f"\n{METHODS[m]}: true class (row) vs prediction (column), % of photos")
        print(" " * 10 + "".join(f"{c:>9s}" for c in data.classes))
        for i, c in enumerate(data.classes):
            row = np.bincount(pred[m][:, y == i].ravel(), minlength=k)
            print(f"{c:10s}" + "".join(f"{v:9.0%}" for v in row / row.sum()))

    if not args.random:
        print("\nAccuracy per held-out object (fine-tuned)")
        objects = np.array(data.objects)
        for o in sorted(set(data.objects)):
            print(f"  {o:32s} {(pred['finetuned'] == y)[:, objects == o].mean():5.0%}")


if __name__ == "__main__":
    main()
