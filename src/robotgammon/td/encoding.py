"""Network inputs.

I use Tesauro's original 196-unit encoding, which is also what PureTD trains on:
for each of the 24 points and each side, four units (n >= 1, n >= 2, n >= 3 and
(n - 3) / 2 when n > 3), then the bar (n / 2) and borne-off checkers (n / 15) for
each side. The position is always seen by the player on roll, so no turn unit.
"""

from __future__ import annotations

import numpy as np

N_INPUTS = 196


def encode_rows(rows: np.ndarray) -> np.ndarray:
    """rows: (N, 50) int8, my 25 slots then the opponent's. Returns (N, 196) float32."""
    r = rows.astype(np.float32)
    out = np.empty((r.shape[0], N_INPUTS), np.float32)
    for side in range(2):
        pts = r[:, side * 25 : side * 25 + 24]
        base = side * 96
        out[:, base + 0 : base + 96 : 4] = pts >= 1
        out[:, base + 1 : base + 96 : 4] = pts >= 2
        out[:, base + 2 : base + 96 : 4] = pts >= 3
        out[:, base + 3 : base + 96 : 4] = np.maximum(pts - 3.0, 0.0) / 2.0
    out[:, 192] = r[:, 24] / 2.0
    out[:, 193] = r[:, 49] / 2.0
    out[:, 194] = (15.0 - r[:, :25].sum(axis=1)) / 15.0
    out[:, 195] = (15.0 - r[:, 25:].sum(axis=1)) / 15.0
    return out


def encode_rows_torch(rows, device=None):
    """Same encoding computed on the GPU from an int8 tensor (saves host work)."""
    import torch

    r = rows.to(device=device, dtype=torch.float32) if device is not None else rows.float()
    parts = []
    for side in range(2):
        pts = r[:, side * 25 : side * 25 + 24]
        units = torch.stack(
            [(pts >= 1).float(), (pts >= 2).float(), (pts >= 3).float(), torch.clamp(pts - 3.0, min=0.0) / 2.0],
            dim=2,
        )
        parts.append(units.reshape(r.shape[0], 96))
    extra = torch.stack(
        [r[:, 24] / 2.0, r[:, 49] / 2.0, (15.0 - r[:, :25].sum(1)) / 15.0, (15.0 - r[:, 25:].sum(1)) / 15.0],
        dim=1,
    )
    return torch.cat(parts + [extra], dim=1)
