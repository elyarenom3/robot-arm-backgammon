"""The value network: an MLP with five outputs.

Outputs are gnubg-style cumulative probabilities for the player on roll: win,
win gammon, win backgammon, lose gammon, lose backgammon. I parameterise them as a
chain of conditionals (P(gammon | win), P(backgammon | gammon), ...) so they can never
contradict each other (a gammon rate above the win rate, say), which a plain sigmoid
head allows and which makes cube decisions go strange.
"""

from __future__ import annotations

import torch
from torch import nn

from .encoding import N_INPUTS


class ProbNet(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (512, 512, 256, 256), n_inputs: int = N_INPUTS):
        super().__init__()
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = []
        prev = n_inputs
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(self.head(self.body(x)))
        win = s[:, 0]
        wg = win * s[:, 1]
        wbg = wg * s[:, 2]
        lg = (1.0 - win) * s[:, 3]
        lbg = lg * s[:, 4]
        return torch.stack([win, wg, wbg, lg, lbg], dim=1)


def equity(p: torch.Tensor) -> torch.Tensor:
    """Cubeless money equity from (N, 5) cumulative probabilities."""
    return 2.0 * p[:, 0] - 1.0 + p[:, 1] + p[:, 2] - p[:, 3] - p[:, 4]


def flip(p: torch.Tensor) -> torch.Tensor:
    """Probabilities seen by the other player."""
    return torch.stack([1.0 - p[:, 0], p[:, 3], p[:, 4], p[:, 1], p[:, 2]], dim=1)


def terminal_probs(points: torch.Tensor) -> torch.Tensor:
    """Mover's probabilities for a finished game worth 1, 2 or 3 points (all wins)."""
    one = torch.ones_like(points, dtype=torch.float32)
    return torch.stack(
        [one, (points >= 2).float(), (points >= 3).float(), torch.zeros_like(one), torch.zeros_like(one)], dim=1
    )


def save_checkpoint(path, net: ProbNet, **meta) -> None:
    torch.save({"model_type": "prob5", "hidden": list(net.hidden), "state_dict": net.state_dict(), **meta}, path)


def load_checkpoint(path, device: str = "cpu") -> tuple[ProbNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ProbNet(tuple(ck["hidden"]))
    net.load_state_dict(ck["state_dict"])
    net.to(device).eval()
    meta = {k: v for k, v in ck.items() if k not in ("state_dict",)}
    return net, meta
