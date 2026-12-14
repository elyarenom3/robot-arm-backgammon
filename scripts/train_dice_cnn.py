"""Train the dice classifier on rendered trays.

    python scripts/train_dice_cnn.py --frames 3000 --epochs 14 --out src/robotgammon/data/dice_cnn.pt

Renders `frames` trays with random rolls (30% of dice deliberately cocked), crops every
die the classical reader finds, trains DiceCNN and reports a confusion matrix on a
held-out split and on freshly rendered test trays.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from robotgammon.perception.learned import CLASSES, rendered_dice_dataset, train_dice_cnn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--test-frames", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="src/robotgammon/data/dice_cnn.pt")
    args = ap.parse_args()

    import torch

    t = time.time()
    crops, labels = rendered_dice_dataset(args.frames, seed=args.seed)
    print(f"{len(crops)} crops from {args.frames} frames in {time.time() - t:.0f}s; class counts {np.bincount(labels, minlength=7).tolist()}")
    model, history, conf = train_dice_cnn(crops, labels, epochs=args.epochs, seed=args.seed, device=args.device)
    test_crops, test_labels = rendered_dice_dataset(args.test_frames, seed=args.seed + 1000)
    from robotgammon.perception.learned import to_tensor

    with torch.no_grad():
        pred = model(to_tensor(test_crops)).argmax(1).numpy()
    test_conf = np.zeros((7, 7), int)
    for a, b in zip(test_labels, pred):
        test_conf[a, b] += 1
    acc = float((pred == test_labels).mean())
    print("test accuracy", round(acc, 4))
    print("rows = truth, cols = predicted:", CLASSES)
    print(test_conf)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    out.with_suffix(".json").write_text(json.dumps({
        "frames": args.frames, "epochs": args.epochs, "history": history, "test_accuracy": acc,
        "test_confusion": test_conf.tolist(), "classes": CLASSES}, indent=1))
    print("saved", out, f"({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
