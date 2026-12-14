"""From a legal play to physical checker transfers.

A play like 24/18*/13 is one checker hitting on the way, but physically it is two
transfers: the hit blot goes to the bar, then my checker goes straight from 24 to 13.
In general I work with net flows: for every location (point, bar, tray) how many of
the mover's checkers leave or arrive. Checkers of one colour are interchangeable, so
any pairing of sources with destinations gives the same final board, and I choose the
pairing and order that keep the arm's travel shortest.

Hit blots move first, so the point is clear when my checker arrives.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.moves import Play
from ..core.position import Color, to_absolute_point
from ..rig.geometry import BoardGeometry, Place, Slot

Loc = tuple[str, int]  # ("point", absolute point) | ("bar", 0) | ("off", 0)


@dataclass(frozen=True)
class Transfer:
    color: Color
    src: Slot
    dst: Slot
    kind: str  # "move", "hit", "bearoff", "enter"

    def __str__(self) -> str:
        def name(s: Slot) -> str:
            if s.place is Place.POINT:
                return f"{s.index}[{s.k}]"
            return f"{s.place.value}[{s.k}]"

        return f"{self.color.name.lower()} {name(self.src)} -> {name(self.dst)} ({self.kind})"


def side_locations(side: Sequence[int], color: Color) -> Counter:
    c: Counter = Counter()
    for i in range(24):
        if side[i]:
            c[("point", to_absolute_point(color, i + 1))] += side[i]
    if side[24]:
        c[("bar", 0)] += side[24]
    off = 15 - sum(side)
    if off:
        c[("off", 0)] += off
    return c


class _Heights:
    """Stack heights as transfers happen, so every pick and place gets its slot index."""

    def __init__(self, white: Sequence[int], black: Sequence[int]):
        self.h: Counter = Counter()
        for color, side in ((Color.WHITE, white), (Color.BLACK, black)):
            for loc, n in side_locations(side, color).items():
                key = loc if loc[0] == "point" else (loc[0], int(color))
                self.h[key] += n

    def key(self, loc: Loc, color: Color):
        return loc if loc[0] == "point" else (loc[0], int(color))

    def slot(self, loc: Loc, color: Color, k: int) -> Slot:
        if loc[0] == "point":
            return Slot(Place.POINT, loc[1], k, color)
        if loc[0] == "bar":
            return Slot(Place.BAR, int(color), k, color)
        return Slot(Place.OFF, int(color), k, color)

    def take(self, loc: Loc, color: Color) -> Slot:
        key = self.key(loc, color)
        if self.h[key] <= 0:
            raise ValueError(f"nothing to take at {loc}")
        self.h[key] -= 1
        return self.slot(loc, color, self.h[key])

    def put(self, loc: Loc, color: Color) -> Slot:
        key = self.key(loc, color)
        s = self.slot(loc, color, self.h[key])
        self.h[key] += 1
        return s


def _realize(pairs: list[tuple[Loc, Loc]], heights: _Heights, color: Color) -> list[tuple[Slot, Slot]]:
    """Concrete slots for an ordered list of (source, destination) locations."""
    h = _Heights.__new__(_Heights)
    h.h = Counter(heights.h)
    return [(h.take(s, color), h.put(d, color)) for s, d in pairs]


def _best_pairs(sources: list[Loc], dests: list[Loc], start: np.ndarray, geom: BoardGeometry, color: Color,
                heights: _Heights):
    """Pairing and order of (source, destination) minimising total arm travel from
    `start`, costed with the actual stack slots. Brute force: a turn has at most four."""
    n = len(sources)
    best, best_cost = None, float("inf")
    perms = list(itertools.permutations(range(n))) if n <= 5 else [tuple(range(n))]
    seen = set()
    for perm in perms:  # which destination each source goes to
        pairs = list(zip(range(n), perm))
        for order in itertools.permutations(pairs) if n <= 4 else [pairs]:
            locs = tuple((sources[si], dests[di]) for si, di in order)
            if locs in seen:
                continue
            seen.add(locs)
            cost, here = 0.0, start
            for a, b in _realize(list(locs), heights, color):
                pa, pb = geom.pose(a).xy(), geom.pose(b).xy()
                cost += float(np.linalg.norm(pa - here) + np.linalg.norm(pb - pa))
                here = pb
            if cost < best_cost - 1e-9:
                best, best_cost = list(locs), cost
    return best, best_cost


def plan_play(white: Sequence[int], black: Sequence[int], mover: Color, play: Play, geom: BoardGeometry,
              start_xy: Sequence[float] | None = None) -> list[Transfer]:
    """Transfers that turn the table from (white, black) into the position after `play`."""
    side = white if mover is Color.WHITE else black
    opp = mover.other
    heights = _Heights(white, black)
    out: list[Transfer] = []
    here = np.asarray(start_xy if start_xy is not None else geom.cfg.get("arm_mount.park", [242.0, -40.0])[:2], float)

    hit_points = [to_absolute_point(mover, s.dst) for s in play.submoves if s.hit]
    # Clear hit blots nearest-first.
    while hit_points:
        hit_points.sort(key=lambda p: float(np.linalg.norm(geom.point_slot(p, 0).xy() - here)))
        p = hit_points.pop(0)
        src = heights.take(("point", p), opp)
        dst = heights.put(("bar", 0), opp)
        out.append(Transfer(opp, src, dst, "hit"))
        here = geom.pose(dst).xy()

    before = side_locations(side, mover)
    after = side_locations(play.result.me, mover)
    sources: list[Loc] = []
    dests: list[Loc] = []
    for loc in sorted(set(before) | set(after)):
        d = after[loc] - before[loc]
        if d < 0:
            sources += [loc] * (-d)
        elif d > 0:
            dests += [loc] * d
    if len(sources) != len(dests):
        raise ValueError("play does not conserve checkers")
    if sources:
        pairs, _ = _best_pairs(sources, dests, here, geom, mover, heights)
        for s, d in pairs:
            kind = "bearoff" if d[0] == "off" else ("enter" if s[0] == "bar" else "move")
            out.append(Transfer(mover, heights.take(s, mover), heights.put(d, mover), kind))
    return out


def travel_mm(transfers: list[Transfer], geom: BoardGeometry, start_xy: Sequence[float]) -> float:
    here = np.asarray(start_xy, float)
    total = 0.0
    for t in transfers:
        a, b = geom.pose(t.src).xy(), geom.pose(t.dst).xy()
        total += float(np.linalg.norm(a - here) + np.linalg.norm(b - a))
        here = b
    return total
