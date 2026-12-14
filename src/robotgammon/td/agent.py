"""My trained net as an Engine, at 0-ply or with a 1-ply expectiminimax on top.

0-ply: evaluate every legal afterstate and take the best.
1-ply: keep the best `top_k` plays by 0-ply, and for each one average over the
opponent's 21 rolls the value of *their* best reply at 0-ply. That is the cheap search
that turns a decent evaluator into a noticeably stronger player.

When both sides are bearing off I use the one-sided bear-off database instead of the
net if it has been built (robotgammon.engine.bearoff).
"""

from __future__ import annotations

import numpy as np
import torch

from ..core.moves import legal_plays
from ..core.position import Position
from ..engine.base import CubeContext, Engine, MoveEval, Probabilities
from .encoding import encode_rows_torch
from .fastmoves import ROLL_WEIGHTS, batch_all_rolls, outcome_of, swap_rows, to_row
from .net import ProbNet, equity, flip, load_checkpoint, terminal_probs


class NetEngine(Engine):
    def __init__(self, net: ProbNet, plies: int = 0, top_k: int = 8, device: str = "cpu", bearoff=None, name: str = "net"):
        self.net = net.to(device).eval()
        self.plies = plies
        self.top_k = top_k
        self.device = torch.device(device)
        self.bearoff = bearoff
        self.name = f"{name}-{plies}ply"
        self._buf = np.empty((400_000, 50), np.int8)
        self._ridx = np.empty(400_000, np.int64)
        self._owner = np.empty(400_000, np.int64)

    @staticmethod
    def load(path: str, plies: int = 0, device: str = "cpu", use_bearoff: bool = False) -> NetEngine:
        net, meta = load_checkpoint(path, device)
        bo = None
        if use_bearoff:
            from ..engine.bearoff import OneSidedBearoff

            bo = OneSidedBearoff.cached()
        return NetEngine(net, plies=plies, device=device, bearoff=bo, name=meta.get("name", "net"))

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def _on_roll(self, rows: np.ndarray) -> torch.Tensor:
        """Probabilities for the player on roll in each row."""
        if len(rows) == 0:
            return torch.empty((0, 5), device=self.device)
        p = self.net(encode_rows_torch(torch.from_numpy(rows), self.device))
        if self.bearoff is not None:
            for i, r in enumerate(rows):
                me, opp = tuple(int(x) for x in r[:25]), tuple(int(x) for x in r[25:])
                if self.bearoff.covers(me) and self.bearoff.covers(opp):
                    p[i] = torch.tensor(self.bearoff.race_probabilities(me, opp).as_tuple(), device=self.device)
        return p

    @torch.no_grad()
    def _after(self, rows: np.ndarray) -> torch.Tensor:
        """Mover's probabilities for afterstates."""
        out = torch.empty((len(rows), 5), device=self.device)
        pts = outcome_of(rows)
        done = pts > 0
        if (~done).any():
            out[self._idx(np.nonzero(~done)[0])] = flip(self._on_roll(swap_rows(rows[~done])))
        if done.any():
            out[self._idx(np.nonzero(done)[0])] = terminal_probs(torch.from_numpy(pts[done]).to(self.device))
        return out

    def _idx(self, a: np.ndarray) -> torch.Tensor:
        # Index tensors have to live where the net does, or a GPU (mps, cuda) run
        # falls over the first time it indexes with one built from numpy.
        return torch.from_numpy(a).to(self.device)

    @torch.no_grad()
    def _one_ply(self, after_rows: np.ndarray) -> torch.Tensor:
        """Mover's probabilities after averaging over the opponent's replies."""
        out = torch.empty((len(after_rows), 5), device=self.device)
        pts = outcome_of(after_rows)
        live = np.nonzero(pts == 0)[0]
        if len(pts) and (pts > 0).any():
            done = np.nonzero(pts > 0)[0]
            out[self._idx(done)] = terminal_probs(torch.from_numpy(pts[done]).to(self.device))
        if len(live) == 0:
            return out
        opp_starts = swap_rows(after_rows[live])
        m = batch_all_rolls(opp_starts, self._buf, self._ridx, self._owner)
        replies = self._after(self._buf[:m])  # opponent's view
        eq = equity(replies).cpu().numpy()
        group = self._owner[:m] * 21 + self._ridx[:m]
        order = np.lexsort((-eq, group))
        first = np.ones(m, bool)
        first[1:] = group[order][1:] != group[order][:-1]
        best = np.full(len(live) * 21, 0, np.int64)
        best[group[order][first]] = order[first]
        best_p = replies[self._idx(best)].reshape(len(live), 21, 5)
        w = torch.from_numpy(ROLL_WEIGHTS.astype(np.float32)).to(self.device)
        opp_p = (best_p * w[None, :, None]).sum(1)
        out[self._idx(live)] = flip(opp_p)
        return out

    # ------------------------------------------------------------------ Engine API
    def evaluate(self, pos: Position, ctx: CubeContext | None = None) -> Probabilities:
        p = self._on_roll(to_row(pos.me, pos.opp)[None, :])[0]
        return Probabilities.from_tuple(p.tolist())

    def rank_plays(self, pos: Position, dice: tuple[int, int], ctx: CubeContext | None = None) -> list[MoveEval]:
        plays = legal_plays(pos, *dice)
        rows = np.stack([to_row(p.result.me, p.result.opp) for p in plays])
        probs = self._after(rows)
        eq = equity(probs)
        order = torch.argsort(eq, descending=True).tolist()
        if self.plies >= 1 and len(plays) > 1:
            cand = order[: self.top_k]
            p1 = self._one_ply(rows[cand])
            e1 = equity(p1)
            sub = torch.argsort(e1, descending=True).tolist()
            ranked = [MoveEval(plays[cand[i]], float(e1[i]), Probabilities.from_tuple(p1[i].tolist())) for i in sub]
            rest = [MoveEval(plays[i], float(eq[i]), Probabilities.from_tuple(probs[i].tolist()), "0-ply") for i in order[self.top_k :]]
            return ranked + rest
        return [MoveEval(plays[i], float(eq[i]), Probabilities.from_tuple(probs[i].tolist())) for i in order]
