"""Batched TD(0) self-play with sampled or exact Bellman backups (PureTD-style).

Each round:
  1. play `games_per_round` games in parallel with the current net (greedy at 0-ply,
     with epsilon-random moves early on for exploration), recording every position the
     player on roll faced before rolling;
  2. compute a target for each recorded position:
       sampled: the value of the afterstate actually reached (one dice roll), seen from
                the recorded player's side; exact when that afterstate ends the game;
       exact:   the average over all 21 rolls of the best afterstate's value, which
                removes the dice noise from the target (the change PureTD credits most);
  3. one epoch of minibatch Adam on (position, target) with binary cross-entropy on the
     five cumulative probabilities.

The README of PureTD (github.com/alexstrehl/puretd) describes the same loop; my
hyperparameters below are starting points, not values copied from their configs.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..core.position import INITIAL_SIDE
from .encoding import encode_rows_torch
from .fastmoves import (
    ROLL_WEIGHTS,
    batch_all_rolls,
    batch_one_roll,
    outcome_of,
    swap_rows,
    to_row,
)
from .net import ProbNet, equity, flip, save_checkpoint, terminal_probs

INITIAL_ROW = to_row(INITIAL_SIDE, INITIAL_SIDE)


@dataclass
class TrainConfig:
    hidden: tuple[int, ...] = (512, 512, 256, 256)
    rounds: int = 1000
    games_per_round: int = 512
    backup: str = "sampled"  # "sampled" or "exact"
    lr: float = 1e-3
    end_lr: float = 1e-4
    batch_size: int = 4096
    epsilon: float = 0.05
    epsilon_end: float = 0.0
    epsilon_decay_rounds: int = 200
    eval_batch: int = 65536
    max_turns: int = 400
    seed: int = 0
    device: str = "cpu"
    out_dir: str = "runs/td"
    eval_every: int = 25
    eval_games: int = 200
    extra: dict = field(default_factory=dict)


class Trainer:
    def __init__(self, cfg: TrainConfig, net: ProbNet | None = None):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.net = (net or ProbNet(tuple(cfg.hidden))).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.round = 0
        self.out = Path(cfg.out_dir)
        self._buf = np.empty((2_000_000, 50), np.int8)
        self._owner = np.empty(2_000_000, np.int64)
        self._ridx = np.empty(2_000_000, np.int64)

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def value_after(self, after_rows: np.ndarray) -> torch.Tensor:
        """Mover's probabilities for afterstates (the opponent is now on roll), on the CPU."""
        out = torch.empty((len(after_rows), 5))
        pts = outcome_of(after_rows)
        done = pts > 0
        live = np.nonzero(~done)[0]
        if len(live):
            swapped = torch.from_numpy(swap_rows(after_rows[live]))
            for s in range(0, len(live), self.cfg.eval_batch):
                chunk = swapped[s : s + self.cfg.eval_batch]
                out[torch.from_numpy(live[s : s + self.cfg.eval_batch])] = flip(self._net_on(chunk))
        if done.any():
            out[torch.from_numpy(np.nonzero(done)[0])] = terminal_probs(torch.from_numpy(pts[done]))
        return out

    def _net_on(self, rows: torch.Tensor) -> torch.Tensor:
        """The net's answer for a batch, back on the CPU.

        Off the CPU I round the batch up to a power of two. Metal compiles and keeps a
        graph for every shape it meets, and every batch of afterstates is a different
        size: my first long run on the GPU got to 42 GB and an hour a round that way."""
        n = len(rows)
        if self.device.type != "cpu":
            full = max(1024, 1 << (n - 1).bit_length())
            rows = torch.cat([rows, rows.new_zeros((full - n, rows.shape[1]))])
        return self.net(encode_rows_torch(rows, self.device)).cpu()[:n]

    @staticmethod
    def _group_argmax(group: np.ndarray, eq: np.ndarray, n_groups: int) -> np.ndarray:
        """Index of the largest eq within each group id 0..n_groups-1."""
        order = np.lexsort((-eq, group))
        g_sorted = group[order]
        first = np.ones(len(order), bool)
        first[1:] = g_sorted[1:] != g_sorted[:-1]
        best = np.full(n_groups, -1, np.int64)
        best[g_sorted[first]] = order[first]
        return best

    # ------------------------------------------------------------------ self-play
    def play_round(self) -> tuple[np.ndarray, np.ndarray]:
        """Play a batch of games; returns (positions, sampled targets)."""
        cfg = self.cfg
        n = cfg.games_per_round
        state = np.tile(INITIAL_ROW, (n, 1))
        alive = np.ones(n, bool)
        eps = self._epsilon()
        positions: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for _ in range(cfg.max_turns):
            idx = np.nonzero(alive)[0]
            if len(idx) == 0:
                break
            starts = state[idx]
            dice = self.rng.integers(1, 7, size=(len(idx), 2))
            m = batch_one_roll(starts, dice, self._buf, self._owner)
            after = self._buf[:m]
            owner = self._owner[:m]
            probs = self.value_after(after)
            eq = equity(probs).numpy()
            if eps > 0:
                # epsilon-greedy per decision: a game that explores this turn picks one
                # of its legal moves at random (the bonus dwarfs any equity). I used to
                # roll the dice per candidate move instead, which with ~20 candidates
                # made most moves random, not 5% of them.
                explore = self.rng.random(len(idx)) < eps
                eq = eq + explore[owner] * self.rng.random(m) * 10.0
            best = self._group_argmax(owner, eq, len(idx))
            chosen = after[best]
            positions.append(starts.copy())
            targets.append(probs[torch.from_numpy(best)].numpy())
            finished = outcome_of(chosen) > 0
            nxt = swap_rows(chosen)
            state[idx] = nxt
            alive[idx[finished]] = False
        return np.concatenate(positions), np.concatenate(targets).astype(np.float32)

    # ------------------------------------------------------------------ exact backups
    @torch.no_grad()
    def exact_targets(self, positions: np.ndarray, chunk: int = 256) -> np.ndarray:
        out = np.empty((len(positions), 5), np.float32)
        weights = torch.from_numpy(ROLL_WEIGHTS.astype(np.float32))
        for s in range(0, len(positions), chunk):
            starts = positions[s : s + chunk]
            m = batch_all_rolls(starts, self._buf, self._ridx, self._owner)
            after, ridx, owner = self._buf[:m], self._ridx[:m], self._owner[:m]
            probs = self.value_after(after)
            eq = equity(probs).numpy()
            group = owner * 21 + ridx
            best = self._group_argmax(group, eq, len(starts) * 21)
            best_p = probs[torch.from_numpy(best)].reshape(len(starts), 21, 5)
            out[s : s + len(starts)] = (best_p * weights[None, :, None]).sum(1).numpy()
        return out

    # ------------------------------------------------------------------ learning
    def _lr(self) -> float:
        cfg = self.cfg
        frac = min(1.0, self.round / max(1, cfg.rounds))
        return cfg.lr * (cfg.end_lr / cfg.lr) ** frac  # geometric decay

    def _epsilon(self) -> float:
        cfg = self.cfg
        frac = min(1.0, self.round / max(1, cfg.epsilon_decay_rounds))
        return cfg.epsilon + (cfg.epsilon_end - cfg.epsilon) * frac

    def train_epoch(self, positions: np.ndarray, targets: np.ndarray) -> float:
        for g in self.opt.param_groups:
            g["lr"] = self._lr()
        self.net.train()
        perm = self.rng.permutation(len(positions))
        if self.device.type != "cpu" and len(perm) > self.cfg.batch_size:
            perm = perm[: len(perm) // self.cfg.batch_size * self.cfg.batch_size]  # whole batches, see _net_on
        x_all = torch.from_numpy(positions)
        y_all = torch.from_numpy(targets).to(self.device)
        total, count = 0.0, 0
        for s in range(0, len(perm), self.cfg.batch_size):
            b = torch.from_numpy(perm[s : s + self.cfg.batch_size])
            x = encode_rows_torch(x_all[b], self.device)
            y = y_all[b.to(self.device)]
            p = self.net(x).clamp(1e-6, 1 - 1e-6)
            loss = torch.nn.functional.binary_cross_entropy(p, y.clamp(0, 1))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item() * len(b)
            count += len(b)
        self.net.eval()
        return total / max(1, count)

    def step(self) -> dict:
        t0 = time.time()
        self.net.eval()
        positions, targets = self.play_round()
        if self.cfg.backup == "exact":
            targets = self.exact_targets(positions)
        loss = self.train_epoch(positions, targets)
        self.round += 1
        return {
            "round": self.round,
            "positions": int(len(positions)),
            "loss": loss,
            "lr": self._lr(),
            "epsilon": self._epsilon(),
            "seconds": time.time() - t0,
        }

    # ------------------------------------------------------------------ driver
    def run(self, evaluate=None, log_fn=print) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2, default=list))
        log = (self.out / "log.jsonl").open("a")
        best = -math.inf
        while self.round < self.cfg.rounds:
            info = self.step()
            if evaluate is not None and self.round % self.cfg.eval_every == 0:
                info["eval"] = evaluate(self)
                score = info["eval"].get("score", -math.inf)
                if score > best:
                    best = score
                    save_checkpoint(self.out / "best.pt", self.net, rounds=self.round, eval=info["eval"])
            if self.round % 10 == 0 or self.round == self.cfg.rounds:
                save_checkpoint(self.out / "last.pt", self.net, rounds=self.round)
            log.write(json.dumps(info) + "\n")
            log.flush()
            log_fn(info)
        log.close()
