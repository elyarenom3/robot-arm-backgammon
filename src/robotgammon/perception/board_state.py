"""Rule-constrained board state estimation.

A detector on its own will sometimes miss a checker or see one that isn't there, and it
can never see how many checkers are hidden in a stack. But I nearly always know a lot
more than the image: I know the position before the human's turn, I know the dice, so
the board after their turn must be one of a few dozen legal positions. That turns
"read the board" into "pick the legal successor that best explains the image", which
is a much easier problem and almost never wrong.

    posterior(s | image) ∝ P(image | s) · P(s | previous position, dice)

The likelihood comes from a confusion model of the detector (fitted on rendered boards,
see `fit_confusion`). The prior is uniform over legal plays by default, or tilted
towards good moves using an engine's equities (people mostly play reasonable moves),
plus some mass on "hasn't moved yet" and on partial moves so I can tell "still moving"
from "done".

When I have lost track entirely (session start, someone bumped the board), `resync`
finds the most likely full position from scratch with a dynamic program over regions
that enforces exactly 15 checkers per colour.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.moves import legal_plays
from ..core.position import Color, Position, to_absolute_point
from ..rig.geometry import BoardGeometry
from .detect import Detection

RegionKey = tuple  # ("point", n) | ("bar", Color) | ("off", Color)


def region_keys(geom: BoardGeometry) -> list[RegionKey]:
    keys: list[RegionKey] = [("point", p) for p in range(1, 25)]
    keys += [("bar", Color.WHITE), ("bar", Color.BLACK), ("off", Color.WHITE), ("off", Color.BLACK)]
    return keys


def region_of(det: Detection, geom: BoardGeometry) -> RegionKey | None:
    kind, idx = det.region
    if kind == "point":
        return ("point", idx)
    if kind == "bar":
        return ("bar", det.color)  # a checker on the bar is filed under its own colour
    if kind == "off":
        return ("off", geom.robot_color)
    if kind == "human_off":
        return ("off", geom.robot_color.other)
    return None


@dataclass
class Observation:
    counts: dict[RegionKey, tuple[int, int]]  # (white, black) detections per region
    stray: int = 0  # detections that fell in no region (between things, off the table)

    @staticmethod
    def from_detections(dets: Sequence[Detection], geom: BoardGeometry) -> Observation:
        counts: dict[RegionKey, list[int]] = {k: [0, 0] for k in region_keys(geom)}
        stray = 0
        for d in dets:
            k = region_of(d, geom)
            if k is None:
                stray += 1
                continue
            counts[k][0 if d.color is Color.WHITE else 1] += 1
        return Observation({k: (v[0], v[1]) for k, v in counts.items()}, stray)


def visible_counts(white: Sequence[int], black: Sequence[int], geom: BoardGeometry) -> dict[RegionKey, tuple[int, int]]:
    """How many checkers of each colour the camera can see in every region, for a
    position given as each side's own 25-entry array. Stacks hide everything past the
    first layer."""
    per_row = geom.per_row
    bar_slots = int(geom.fixtures["bar_slots"])
    tray = int(geom.fixtures["bearoff_tray"]["cols"]) * int(geom.fixtures["bearoff_tray"]["rows"])
    out: dict[RegionKey, list[int]] = {k: [0, 0] for k in region_keys(geom)}
    for ci, (color, side) in enumerate(((Color.WHITE, white), (Color.BLACK, black))):
        for i in range(24):
            n = side[i]
            if n:
                out[("point", to_absolute_point(color, i + 1))][ci] += min(n, per_row)
        out[("bar", color)][ci] += min(side[24], bar_slots)
        off = 15 - sum(side)
        out[("off", color)][ci] += min(off, tray)
    return {k: (v[0], v[1]) for k, v in out.items()}


# ---------------------------------------------------------------------- the detector's confusion model
@dataclass
class ConfusionModel:
    """P(observed count | visible count) for one colour in one region: every visible
    checker is detected with probability 1 - p_miss (and then reported in the wrong
    colour with probability p_swap), plus Poisson false alarms at rate fp_rate.

    p_miss is (white, black) for each kind of region, because they're nothing alike: I
    hardly ever miss a white checker, and a black one on a dark point much more easily."""

    p_miss: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {"point": (0.01, 0.01), "bar": (0.02, 0.02), "off": (0.03, 0.03)})
    fp_rate: dict[str, float] = field(default_factory=lambda: {"point": 0.003, "bar": 0.005, "off": 0.01})
    p_swap: float = 0.002
    n_max: int = 16

    def __post_init__(self):
        self._tables: dict = {}

    def _table(self, kind: str, color: int) -> np.ndarray:
        """log P(k observed of this colour | n visible of this colour, m visible of the other)."""
        if (kind, color) in self._tables:
            return self._tables[kind, color]
        n_max = self.n_max
        rates = self.p_miss.get(kind, (0.02, 0.02))
        pm, pm_other = rates[color], rates[1 - color]
        lam = self.fp_rate.get(kind, 0.005)
        ps = self.p_swap
        tab = np.full((n_max, n_max, n_max), -50.0)
        pois = np.array([math.exp(-lam) * lam**j / math.factorial(j) for j in range(n_max)])
        for n in range(n_max):
            keep = np.array([math.comb(n, j) * ((1 - pm) * (1 - ps)) ** j * (1 - (1 - pm) * (1 - ps)) ** (n - j)
                             for j in range(n + 1)])
            for m in range(n_max):
                swap_in = np.array([math.comb(m, j) * ((1 - pm_other) * ps) ** j * (1 - (1 - pm_other) * ps) ** (m - j)
                                    for j in range(m + 1)])
                dist = np.convolve(np.convolve(keep, swap_in), pois)[:n_max]
                tab[n, m, :] = np.log(np.maximum(dist, 1e-22))
        self._tables[kind, color] = tab
        return tab

    def loglik(self, kind: str, vis: tuple[int, int], obs: tuple[int, int]) -> float:
        white, black = self._table(kind, 0), self._table(kind, 1)
        nm = self.n_max - 1
        w, b = min(vis[0], nm), min(vis[1], nm)
        ow, ob = min(obs[0], nm), min(obs[1], nm)
        return float(white[w, b, ow] + black[b, w, ob])

    def to_dict(self) -> dict:
        return {"p_miss": self.p_miss, "fp_rate": self.fp_rate, "p_swap": self.p_swap}

    @staticmethod
    def from_dict(d: dict) -> ConfusionModel:
        miss = {k: tuple(v) if isinstance(v, (list, tuple)) else (v, v) for k, v in d["p_miss"].items()}
        return ConfusionModel(miss, dict(d["fp_rate"]), float(d["p_swap"]))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @staticmethod
    def load(path) -> ConfusionModel:
        return ConfusionModel.from_dict(json.loads(Path(path).read_text()))

    @staticmethod
    def default() -> ConfusionModel:
        p = Path(__file__).resolve().parents[1] / "data" / "confusion.json"
        return ConfusionModel.load(p) if p.exists() else ConfusionModel()

    @staticmethod
    def fit(pairs: Sequence[tuple[str, tuple[int, int], tuple[int, int]]], prior_n: float = 20.0,
            at_least: float = 0.01) -> ConfusionModel:
        """Fit from (region kind, visible (w, b), observed (w, b)) pairs. Simple
        moment estimates with a weak prior so rare cases don't produce zeros.

        I never believe I miss fewer than `at_least`. A real camera will do worse than my
        rendered pictures, and when I take checkers away at random to act that out, this
        makes me wrong less often and sure more often. With perfect pictures it costs
        almost nothing."""
        base = ConfusionModel()
        out = ConfusionModel(dict(base.p_miss), dict(base.fp_rate), base.p_swap)
        for kind in base.p_miss:
            sel = [(v, o) for k, v, o in pairs if k == kind]
            vis = [sum(v[c] for v, _ in sel) for c in (0, 1)]
            found = [sum(min(o[c], v[c]) for v, o in sel) for c in (0, 1)]
            extra = sum(max(0, o[0] - v[0]) + max(0, o[1] - v[1]) for v, o in sel)
            white, black = ((vis[c] - found[c] + prior_n * base.p_miss[kind][c]) / (vis[c] + prior_n) for c in (0, 1))
            out.p_miss[kind] = (max(white, at_least), max(black, at_least))
            out.fp_rate[kind] = (extra + prior_n * base.fp_rate[kind]) / (len(sel) + prior_n)
        return out


# ---------------------------------------------------------------------- estimation
@dataclass
class Candidate:
    white: tuple[int, ...]
    black: tuple[int, ...]
    label: str  # "move", "unchanged", "partial"
    play: object = None
    log_prior: float = 0.0
    log_lik: float = 0.0
    posterior: float = 0.0


@dataclass
class Estimate:
    candidates: list[Candidate]

    @property
    def best(self) -> Candidate:
        return self.candidates[0]

    @property
    def confidence(self) -> float:
        return self.candidates[0].posterior

    def margin(self) -> float:
        if len(self.candidates) < 2:
            return math.inf
        return self.candidates[0].log_lik + self.candidates[0].log_prior - (
            self.candidates[1].log_lik + self.candidates[1].log_prior)


def _sides(color: Color, pos: Position) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (pos.me, pos.opp) if color is Color.WHITE else (pos.opp, pos.me)


class BoardStateEstimator:
    def __init__(self, geom: BoardGeometry, model: ConfusionModel | None = None):
        self.geom = geom
        self.model = model or ConfusionModel.default()
        self.keys = region_keys(geom)

    def loglik(self, white, black, obs: Observation) -> float:
        vis = visible_counts(white, black, self.geom)
        total = 0.0
        for k in self.keys:
            total += self.model.loglik(k[0], vis[k], obs.counts.get(k, (0, 0)))
        return total

    def rank(self, cands: list[Candidate], obs: Observation) -> Estimate:
        for c in cands:
            c.log_lik = self.loglik(c.white, c.black, obs)
        scores = np.array([c.log_lik + c.log_prior for c in cands])
        p = np.exp(scores - scores.max())
        p /= p.sum()
        for c, pi in zip(cands, p):
            c.posterior = float(pi)
        return Estimate(sorted(cands, key=lambda c: -c.posterior))

    def after_roll(self, white, black, mover: Color, dice: tuple[int, int], obs: Observation,
                   equities: dict | None = None, temperature: float = 0.15, p_unchanged: float = 0.15,
                   partial: bool = True, p_partial: float = 0.15) -> Estimate:
        """Which position is on the table after `mover` played `dice` (or is still
        playing)? `equities` optionally maps result Position -> equity for the mover."""
        pos = Position(tuple(white), tuple(black)) if mover is Color.WHITE else Position(tuple(black), tuple(white))
        plays = legal_plays(pos, dice[0], dice[1])
        moves: list[Candidate] = []
        for pl in plays:
            w, b = _sides(mover, pl.result)
            moves.append(Candidate(tuple(w), tuple(b), "move", pl))
        if equities:
            eq = np.array([equities.get(c.play.result, min(equities.values())) for c in moves])
            logits = (eq - eq.max()) / temperature
            lp = logits - np.log(np.exp(logits).sum())
        else:
            lp = np.full(len(moves), -math.log(max(1, len(moves))))
        p_move = 1.0 - p_unchanged - (p_partial if partial else 0.0)
        for c, v in zip(moves, lp):
            c.log_prior = math.log(p_move) + float(v)
        cands = list(moves)
        finals = {(c.white, c.black) for c in moves}
        if (tuple(white), tuple(black)) not in finals:
            cands.append(Candidate(tuple(white), tuple(black), "unchanged", None, math.log(p_unchanged)))
        if partial:
            seen = set(finals) | {(tuple(white), tuple(black))}
            parts = []

            def add(p: Position) -> None:
                key = _sides(mover, p)
                if key not in seen:
                    seen.add(key)
                    parts.append(Candidate(tuple(key[0]), tuple(key[1]), "partial", None))

            for pl in plays:
                cur = pos
                for i, sm in enumerate(pl.submoves):
                    if sm.hit:
                        # People often lift the blot off first and only then bring
                        # their own checker in: the victim is on the bar already.
                        add(_hit_only(cur, sm))
                    cur = _apply_submove(cur, sm)
                    if i < len(pl.submoves) - 1:
                        add(cur)
            for c in parts:
                c.log_prior = math.log(p_partial) - math.log(len(parts))
            cands += parts
        return self.rank(cands, obs)

    # ------------------------------------------------------------------ cold start
    def resync(self, obs: Observation, hint: tuple[Sequence[int], Sequence[int]] | None = None,
               hint_weight: float = 2.0) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
        """Most likely full position with 15 checkers a side, from the image alone (plus
        an optional previous position to break ties between hidden stacks). Returns
        (white, black, ambiguous)."""
        keys = self.keys
        per_row = self.geom.per_row
        n = 16
        neg = -1e18
        dp = np.full((n, n), neg)
        dp[0, 0] = 0.0
        back = []
        hint_vis = None
        if hint is not None:
            hint_vis = _region_totals(hint[0], hint[1])
        for k in keys:
            kind = k[0]
            o = obs.counts.get(k, (0, 0))
            opts = []
            if kind == "point":
                opts = [(w, 0) for w in range(n)] + [(0, b) for b in range(1, n)]
            elif kind in ("bar", "off"):
                own = k[1]
                opts = [(c, 0) if own is Color.WHITE else (0, c) for c in range(n)]
            scores = {}
            for w, b in opts:
                if kind == "point":
                    vis = (min(w, per_row), min(b, per_row))
                elif kind == "bar":
                    s = int(self.geom.fixtures["bar_slots"])
                    vis = (min(w, s), min(b, s))
                else:
                    vis = (w, b)
                s = self.model.loglik(kind, vis, o)
                if hint_vis is not None:
                    hw, hb = hint_vis.get(k, (0, 0))
                    s -= hint_weight * (abs(w - hw) + abs(b - hb))
                else:
                    s -= 0.01 * (w + b)  # mild preference for not inventing hidden checkers
                scores[(w, b)] = s
            new = np.full((n, n), neg)
            arg = {}
            for (w, b), s in scores.items():
                if w == 0 and b == 0:
                    cand = dp + s
                    better = cand > new
                    new[better] = cand[better]
                    for i, j in zip(*np.nonzero(better)):
                        arg[(i, j)] = (i, j, 0, 0)
                    continue
                cand = np.full((n, n), neg)
                cand[w:, b:] = dp[: n - w, : n - b] + s
                better = cand > new
                new[better] = cand[better]
                for i, j in zip(*np.nonzero(better)):
                    arg[(i, j)] = (i - w, j - b, w, b)
            back.append(arg)
            dp = new
        # Walk back from (15, 15).
        white = [0] * 25
        black = [0] * 25
        i, j = 15, 15
        assign = {}
        for k, arg in zip(reversed(keys), reversed(back)):
            pi, pj, w, b = arg[(i, j)]
            assign[k] = (w, b)
            i, j = pi, pj
        for k, (w, b) in assign.items():
            if k[0] == "point":
                p = k[1]
                if w:
                    white[p - 1] = w
                if b:
                    black[24 - p] = b
            elif k[0] == "bar":
                if k[1] is Color.WHITE:
                    white[24] = w
                else:
                    black[24] = b
        vis_full = any(v[0] >= per_row or v[1] >= per_row for v in obs.counts.values())
        detected = sum(a + b for a, b in obs.counts.values())
        ambiguous = vis_full and detected < 30 and hint is None
        return tuple(white), tuple(black), ambiguous

    def explains(self, cand: Candidate, obs: Observation, margin: float) -> bool:
        """Does this candidate explain the image nearly as well as the best
        unconstrained fit (any 15 + 15 checkers)?"""
        white, black, _ = self.resync(obs, hint=(cand.white, cand.black))
        return self.loglik(white, black, obs) - cand.log_lik < margin


def _region_totals(white, black) -> dict[RegionKey, tuple[int, int]]:
    out: dict[RegionKey, list[int]] = {}
    for ci, (color, side) in enumerate(((Color.WHITE, white), (Color.BLACK, black))):
        for i in range(24):
            if side[i]:
                out.setdefault(("point", to_absolute_point(color, i + 1)), [0, 0])[ci] += side[i]
        out.setdefault(("bar", color), [0, 0])[ci] += side[24]
        out.setdefault(("off", color), [0, 0])[ci] += 15 - sum(side)
    return {k: (v[0], v[1]) for k, v in out.items()}


def _hit_only(pos: Position, sm) -> Position:
    """The blot a submove hits moved to the bar, the hitter not moved yet."""
    me, opp = list(pos.me), list(pos.opp)
    opp[25 - sm.dst - 1] -= 1
    opp[24] += 1
    return Position(tuple(me), tuple(opp))


def _apply_submove(pos: Position, sm) -> Position:
    me, opp = list(pos.me), list(pos.opp)
    me[sm.src - 1] -= 1
    if sm.dst > 0:
        me[sm.dst - 1] += 1
        if sm.hit:
            opp[25 - sm.dst - 1] -= 1
            opp[24] += 1
    return Position(tuple(me), tuple(opp))
