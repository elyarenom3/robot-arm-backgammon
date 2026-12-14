"""One-sided bear-off database, computed from scratch.

For every way of putting up to N checkers on the six home points I store the
distribution of the number of rolls needed to bear them all off, playing each roll to
minimise the expected number of rolls (the classic one-sided database). For positions
with all 15 checkers still on the board I also store the distribution of rolls needed
to get the *first* checker off, which gives gammon chances in pure races.

Two such distributions give race winning chances: if I am on roll and need n rolls, I
win when the opponent needs at least n. That is not exactly the two-sided optimum
(gnubg's two-sided database is exact for small positions), but it is very close, and
gnubg itself uses the same trick for larger bear-offs.

The full 15-checker table has C(21, 6) = 54,264 positions and takes a few minutes in
pure Python, so I cache it under ~/.cache/robotgammon.
"""

from __future__ import annotations

import itertools
import os
from functools import cache
from pathlib import Path

import numpy as np

from ..core.moves import ALL_ROLLS
from .base import Probabilities

MAX_ROLLS = 32


def home_positions(max_checkers: int) -> list[tuple[int, ...]]:
    """All 6-tuples with sum <= max_checkers, ordered by pip count (successors first)."""
    out = [
        c
        for c in itertools.product(range(max_checkers + 1), repeat=6)
        if sum(c) <= max_checkers
    ]
    out.sort(key=lambda c: (sum((i + 1) * n for i, n in enumerate(c)), sum(c)))
    return out


def _single_steps(pos: tuple[int, ...], die: int) -> list[tuple[int, ...]]:
    res = []
    highest = max((i for i in range(6) if pos[i]), default=-1)
    for i in range(highest, -1, -1):
        if not pos[i]:
            continue
        dst = i - die
        if dst >= 0 or dst == -1 or i == highest:
            nxt = list(pos)
            nxt[i] -= 1
            if dst >= 0:
                nxt[dst] += 1
            res.append(tuple(nxt))
    return res


@cache
def bearoff_successors(pos: tuple[int, ...], d1: int, d2: int) -> tuple[tuple[int, ...], ...]:
    """Distinct positions reachable with the roll, using as many dice as possible."""
    orders = [(d1,) * 4] if d1 == d2 else [(d1, d2), (d2, d1)]
    leaves: set[tuple[int, ...]] = set()
    for order in orders:
        frontier = {pos}
        for die in order:
            nxt = set()
            for p in frontier:
                if sum(p) == 0:
                    nxt.add(p)
                    continue
                nxt.update(_single_steps(p, die))
            if not nxt:
                break
            frontier = nxt
        leaves |= frontier
    return tuple(leaves)


class OneSidedBearoff:
    def __init__(self, max_checkers: int, positions: list[tuple[int, ...]], dist: np.ndarray, gammon: np.ndarray):
        self.max_checkers = max_checkers
        self.positions = positions
        self.index = {p: i for i, p in enumerate(positions)}
        self.dist = dist  # dist[i, n] = P(need exactly n rolls)
        self.gammon = gammon  # gammon[i, n] = P(first checker off on roll n), only for 15 checkers
        self.mean = (dist * np.arange(dist.shape[1])).sum(axis=1)

    @staticmethod
    def build(max_checkers: int = 15, progress: bool = False) -> OneSidedBearoff:
        positions = home_positions(max_checkers)
        index = {p: i for i, p in enumerate(positions)}
        n = len(positions)
        dist = np.zeros((n, MAX_ROLLS))
        mean = np.zeros(n)
        dist[index[(0,) * 6], 0] = 1.0
        for k, pos in enumerate(positions):
            if sum(pos) == 0:
                continue
            acc = np.zeros(MAX_ROLLS)
            m = 1.0
            for d1, d2, w in ALL_ROLLS:
                best = min((index[s] for s in bearoff_successors(pos, d1, d2)), key=mean.__getitem__)
                acc += w / 36.0 * dist[best]
                m += w / 36.0 * mean[best]
            dist[k, 1:] = acc[:-1]
            mean[k] = m
            if progress and k % 5000 == 0:
                print(f"bearoff {k}/{n}")
        gammon = np.zeros((n, MAX_ROLLS))
        if max_checkers == 15:
            gmean = np.zeros(n)
            for k, pos in enumerate(positions):
                if sum(pos) != 15:
                    continue
                acc = np.zeros(MAX_ROLLS)
                gm = 0.0
                for d1, d2, w in ALL_ROLLS:
                    succ = bearoff_successors(pos, d1, d2)
                    if any(sum(s) < 15 for s in succ):
                        acc[1] += w / 36.0
                        gm += w / 36.0
                    else:
                        best = min(succ, key=lambda s: gmean[index[s]])
                        acc[1:] += w / 36.0 * gammon[index[best], :-1]
                        gm += w / 36.0 * (1 + gmean[index[best]])
                gammon[k] = acc
                gmean[k] = gm
        return OneSidedBearoff(max_checkers, positions, dist, gammon)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            max_checkers=self.max_checkers,
            positions=np.array(self.positions, dtype=np.int8),
            dist=self.dist.astype(np.float32),
            gammon=self.gammon.astype(np.float32),
        )

    @staticmethod
    def load(path: str | Path) -> OneSidedBearoff:
        z = np.load(path)
        positions = [tuple(int(x) for x in row) for row in z["positions"]]
        return OneSidedBearoff(int(z["max_checkers"]), positions, z["dist"].astype(float), z["gammon"].astype(float))

    @staticmethod
    def cached(max_checkers: int = 15) -> OneSidedBearoff:
        cache = Path(os.environ.get("ROBOTGAMMON_CACHE", Path.home() / ".cache" / "robotgammon"))
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"bearoff_os_{max_checkers}.npz"
        if path.exists():
            return OneSidedBearoff.load(path)
        db = OneSidedBearoff.build(max_checkers)
        db.save(path)
        return db

    # ------------------------------------------------------------------ queries
    def covers(self, side: tuple[int, ...]) -> bool:
        """True if every checker of this 25-slot side is home (or off) and the table is big enough."""
        return all(n == 0 for n in side[6:]) and sum(side) <= self.max_checkers

    def distribution(self, home: tuple[int, ...]) -> np.ndarray:
        return self.dist[self.index[tuple(home[:6])]]

    def race_probabilities(self, me: tuple[int, ...], opp: tuple[int, ...]) -> Probabilities:
        """Outcome probabilities for the player on roll when both sides are bearing off."""
        a = self.distribution(me)
        b = self.distribution(opp)
        b_tail = np.cumsum(b[::-1])[::-1]  # b_tail[n] = P(opp needs >= n rolls)
        win = float(np.sum(a[1:] * b_tail[1:]))
        wg = 0.0
        lg = 0.0
        if sum(opp) == 15 and self.max_checkers == 15:
            g = self.gammon[self.index[tuple(opp[:6])]]
            g_tail = np.cumsum(g[::-1])[::-1]
            # I win a gammon if I finish before the opponent gets a checker off.
            wg = float(np.sum(a[1:] * g_tail[1:]))
        if sum(me) == 15 and self.max_checkers == 15:
            g = self.gammon[self.index[tuple(me[:6])]]
            # The opponent rolls second: finishing on their roll n beats my first checker
            # off only if that comes on my roll n + 1 or later.
            g_tail = np.cumsum(g[::-1])[::-1]
            lg = float(np.sum(b[1:] * np.append(g_tail[2:], 0.0)))
        return Probabilities(win, wg, 0.0, lg, 0.0)
