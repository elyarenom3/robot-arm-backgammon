"""Learned perception models, trained entirely on rendered images.

DiceCNN: a small convolutional net that looks at a crop of one die in the rectified
tray and says which face is up, or that the die is not lying flat (class 0). The
classical reader still finds the dice (bright blobs are easy); the net makes the call
that the hand-made features struggle with. Trained on the renderer with heavy domain
randomisation, so on the rig it should be fine-tuned on a few hundred real crops
(`scripts/train_dice_cnn.py --real <folder>` takes labelled crops too).

YOLO export: `export_yolo_dataset` writes rendered frames plus YOLO-format boxes for
white checkers, black checkers and dice, for anyone who wants to train an
off-the-shelf detector (ultralytics, RF-DETR) instead of my Hough detector.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dice import DiceReader, DiceReading

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

CROP_MM = 30.0
CROP_PX = 64
CLASSES = ("cocked", "1", "2", "3", "4", "5", "6")


def die_crops(reader: DiceReader, img: np.ndarray) -> tuple[list[np.ndarray], DiceReading]:
    """Square crops (CROP_PX, 30 mm wide) centred on every die the classical reader found."""
    reading = reader.read(img)
    top = reader.rect.rectify(img)
    half = CROP_MM / 2 / reader.rect.mm_per_px
    crops = []
    for d in reading.dice:
        u, v = reader.rect.board_to_px([d.xy])[0]
        src = np.array([[u - half, v - half], [u + half, v - half], [u + half, v + half]], np.float32)
        dst = np.array([[0, 0], [CROP_PX, 0], [CROP_PX, CROP_PX]], np.float32)
        m = cv2.getAffineTransform(src, dst)
        crops.append(cv2.warpAffine(top, m, (CROP_PX, CROP_PX), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT))
    return crops, reading


def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


def make_dice_cnn():
    torch, nn = _torch()

    class DiceCNN(nn.Module):
        def __init__(self):
            super().__init__()

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                     nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

            self.features = nn.Sequential(block(3, 24), block(24, 48), block(48, 64), block(64, 96))
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(96 * 4 * 4, 128), nn.ReLU(),
                                      nn.Linear(128, len(CLASSES)))

        def forward(self, x):
            return self.head(self.features(x))

    return DiceCNN()


def to_tensor(crops: list[np.ndarray]):
    torch, _ = _torch()
    x = np.stack(crops).astype(np.float32) / 255.0
    x = (x - 0.5) / 0.25
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


@dataclass
class DiceCNNReader:
    """Classical localisation, learned classification."""

    reader: DiceReader
    model: object
    min_conf: float = 0.8

    @staticmethod
    def load(reader: DiceReader, path: str | Path | None = None) -> DiceCNNReader | None:
        try:
            torch, _ = _torch()
        except ImportError:
            return None
        p = Path(path) if path else Path(__file__).resolve().parents[1] / "data" / "dice_cnn.pt"
        if not p.exists():
            return None
        model = make_dice_cnn()
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        model.eval()
        return DiceCNNReader(reader, model)

    def read(self, img: np.ndarray) -> DiceReading:
        torch, _ = _torch()
        crops, reading = die_crops(self.reader, img)
        if not crops:
            return reading
        with torch.no_grad():
            p = torch.softmax(self.model(to_tensor(crops)), 1).numpy()
        for d, pi in zip(reading.dice, p):
            k = int(pi.argmax())
            d.cocked = k == 0 or (pi[0] > 0.3)
            d.value = k if k > 0 else int(pi[1:].argmax()) + 1
            d.confidence = float(pi[k]) if k > 0 and not d.cocked else float(pi[0]) * 0.5
            if d.confidence < self.min_conf and not d.cocked:
                d.confidence *= 0.5
        return reading


# ---------------------------------------------------------------------- training data
def rendered_dice_dataset(n_frames: int, seed: int = 0, p_cocked: float = 0.3):
    """(crops, labels) from rendered trays, labels as indices into CLASSES."""
    from ..core.position import INITIAL_SIDE
    from ..sim.rig import build_sim_rig
    from .render import Renderer, RenderStyle, default_camera

    rig = build_sim_rig(seed=seed, calibrate_arm=False)
    rig.ctl.park()
    w = rig.world
    w.set_position(INITIAL_SIDE, INITIAL_SIDE)
    w.set_dice([1, 1])
    rng = np.random.default_rng(seed)
    crops, labels = [], []
    renderers = {}
    for _i in range(n_frames):
        cam_seed = int(rng.integers(0, 8))  # a few slightly different camera placements
        if cam_seed not in renderers:
            r = Renderer(rig.geom, default_camera(seed=cam_seed))
            renderers[cam_seed] = (r, DiceReader(rig.geom, r.cam))
        r, reader = renderers[cam_seed]
        w.human_roll()
        for d in w.dice:
            d.cocked = bool(rng.random() < p_cocked)
        img = r.render(w.snapshot(), RenderStyle.randomize(rng), rng)
        cs, reading = die_crops(reader, img)
        for c, d in zip(cs, reading.dice):
            true = min(w.dice, key=lambda t: np.hypot(t.pos[0] - d.xy[0], t.pos[1] - d.xy[1]))
            if np.hypot(true.pos[0] - d.xy[0], true.pos[1] - d.xy[1]) > 12:
                continue
            crops.append(c)
            labels.append(0 if true.cocked else true.value)
    return crops, np.array(labels, int)


def augment(x, rng: np.random.Generator):
    """Random 90-degree turns and flips (a die face looks the same either way) plus
    brightness jitter, on a (N, 3, H, W) tensor."""
    torch, _ = _torch()
    k = int(rng.integers(0, 4))
    x = torch.rot90(x, k, dims=(2, 3))
    if rng.random() < 0.5:
        x = torch.flip(x, dims=(3,))
    gain = torch.from_numpy(rng.uniform(0.85, 1.15, (x.shape[0], 1, 1, 1)).astype(np.float32))
    return x * gain


def train_dice_cnn(crops, labels, epochs: int = 12, lr: float = 2e-3, batch: int = 128, seed: int = 0,
                   device: str = "cpu", val_frac: float = 0.15, log=print):
    torch, nn = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = to_tensor(crops)
    y = torch.from_numpy(np.asarray(labels))
    idx = rng.permutation(len(y))
    n_val = int(len(y) * val_frac)
    va, tr = idx[:n_val], idx[n_val:]
    model = make_dice_cnn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(tr) + batch - 1) // batch))
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        total = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb = augment(x[b], rng).to(device)
            loss = loss_fn(model(xb), y[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            pred = model(x[va].to(device)).argmax(1).cpu()
        acc = float((pred == y[va]).float().mean())
        history.append({"epoch": ep + 1, "loss": total / len(tr), "val_acc": acc})
        log(f"epoch {ep + 1}: loss {total / len(tr):.4f} val acc {acc:.4f}")
    model = model.to("cpu").eval()
    with torch.no_grad():
        pred = model(x[va]).argmax(1)
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(y[va].numpy(), pred.numpy()):
        conf[t, p] += 1
    return model, history, conf


# ---------------------------------------------------------------------- detector datasets
def export_yolo_dataset(out_dir: str | Path, n_frames: int, seed: int = 0) -> Path:
    """Rendered frames + YOLO labels (class cx cy w h, normalised) for checkers and dice."""
    from ..core.position import Color
    from ..core.sampling import random_positions
    from ..sim.rig import build_sim_rig
    from .render import Renderer, RenderStyle

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rig = build_sim_rig(seed=seed, calibrate_arm=False)
    rig.ctl.park()
    w = rig.world
    r = Renderer(rig.geom)
    rng = np.random.default_rng(seed)
    w.set_dice([1, 1])
    size = float(rig.geom.fixtures["die_size"])
    for i, pos in enumerate(random_positions(n_frames, seed=seed)):
        w.set_position(pos.me, pos.opp, sloppiness=2.5)
        w.human_roll()
        img = r.render(w.snapshot(), RenderStyle.randomize(rng), rng)
        h, wd = img.shape[:2]
        lines = []
        for c in w.checkers:
            top = np.array([c.pos[0], c.pos[1], c.top])
            ring = top + np.array([[rig.geom.cd / 2 * np.cos(a), rig.geom.cd / 2 * np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, 16)])
            px = r.cam.project(ring)
            x0, y0 = px.min(0)
            x1, y1 = px.max(0)
            cls = 0 if c.color is Color.WHITE else 1
            lines.append(f"{cls} {(x0 + x1) / 2 / wd:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / wd:.6f} {(y1 - y0) / h:.6f}")
        for d in w.dice:
            box = np.array([[d.pos[0] + sx * size / 2, d.pos[1] + sy * size / 2, z]
                            for sx in (-1, 1) for sy in (-1, 1) for z in (0, size)])
            px = r.cam.project(box)
            x0, y0 = px.min(0)
            x1, y1 = px.max(0)
            lines.append(f"2 {(x0 + x1) / 2 / wd:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / wd:.6f} {(y1 - y0) / h:.6f}")
        cv2.imwrite(str(out / "images" / f"{i:05d}.jpg"), img)
        (out / "labels" / f"{i:05d}.txt").write_text("\n".join(lines) + "\n")
    (out / "data.yaml").write_text(json.dumps({"path": str(out), "train": "images", "val": "images",
                                               "names": {0: "white", 1: "black", 2: "die"}}, indent=1))
    return out
