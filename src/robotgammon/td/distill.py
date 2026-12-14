"""Fine-tune on positions relabelled by gnubg.

The self-play net is the main event; this is the refinement step on top. I sample
positions from the net's own games, have gnubg evaluate them (cubeless, 2-ply by
default) and do supervised epochs with the same cross-entropy loss. Plain distillation
on its own tends to plateau below search engines, which is why TD stays the core.
"""

from __future__ import annotations

import numpy as np
import torch

from .net import ProbNet
from .trainer import Trainer


def gnubg_labels(rows: np.ndarray, plies: int = 2) -> np.ndarray:
    import gnubg

    from ..engine.gnubg_engine import _LOCK, _gnubg

    g = _gnubg()
    ci = g.cubeinfo(1, -1, 1, 0, (0, 0), 0)
    ec = g.evalcontext(0, plies, 1, 1, 0.0)
    out = np.empty((len(rows), 5), np.float32)
    with _LOCK:
        for i, r in enumerate(rows):
            board = (tuple(int(x) for x in r[25:]), tuple(int(x) for x in r[:25]))
            out[i] = gnubg.evaluate(board, ci, ec)[:5]
    return out


def distill(trainer: Trainer, n_positions: int = 100_000, plies: int = 2, epochs: int = 3, log_fn=print) -> ProbNet:
    rows: list[np.ndarray] = []
    total = 0
    while total < n_positions:
        pos, _ = trainer.play_round()
        rows.append(pos)
        total += len(pos)
    data = np.concatenate(rows)[:n_positions]
    labels = gnubg_labels(data, plies)
    for e in range(epochs):
        loss = trainer.train_epoch(data, labels)
        log_fn({"distill_epoch": e, "loss": loss})
    return trainer.net


@torch.no_grad()
def agreement_with(trainer: Trainer, rows: np.ndarray, labels: np.ndarray) -> float:
    from .encoding import encode_rows_torch

    p = trainer.net(encode_rows_torch(torch.from_numpy(rows), trainer.device)).cpu().numpy()
    return float(np.mean(np.abs(p - labels)))
