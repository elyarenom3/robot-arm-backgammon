"""Match equity tables.

The robot plays real matches, so it needs match winning chances (MWC) both for cube
decisions made by my own net (robotgammon.engine.cube) and for the side screen.

I load gnubg's XML tables. The Kazaross-XG2 table ships with the gnubg Python wheel,
so `MatchEquityTable.default()` finds it there; any other gnubg MET file works too.
If neither is around I fall back to a table I compute myself with a cubeless
recursion. That fallback is rough (it ignores the cube before Crawford), and I only
use it so tests and the simulator run on a bare install.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class MatchEquityTable:
    name: str
    pre: np.ndarray  # pre[i, j]: MWC when I need i+1 points and the opponent j+1
    post: np.ndarray  # post[k]: MWC of the trailer needing k+1 vs a leader at 1-away, post-Crawford

    @property
    def size(self) -> int:
        return self.pre.shape[0]

    def mwc(self, my_away: int, opp_away: int, crawford_played: bool = False) -> float:
        """My match winning chance before a game starts.

        `crawford_played` says whether the Crawford game is already behind us. If one
        side is 1-away and it is not, the next game *is* the Crawford game, which the
        pre-Crawford table covers in its first row and column.
        """
        if my_away <= 0:
            return 1.0
        if opp_away <= 0:
            return 0.0
        if my_away == 1 and opp_away == 1:
            return 0.5
        if crawford_played and (my_away == 1 or opp_away == 1):
            if my_away == 1:
                return 1.0 - self._post(opp_away)
            return self._post(my_away)
        return self._pre(my_away, opp_away)

    def _pre(self, a: int, b: int) -> float:
        n = self.size
        if a > n or b > n:
            return _extrapolate(a, b)
        return float(self.pre[a - 1, b - 1])

    def _post(self, k: int) -> float:
        if k > len(self.post):
            return float(self.post[-1]) * 0.5 ** ((k - len(self.post)) / 2)
        return float(self.post[k - 1])

    # ------------------------------------------------------------------ loaders
    @staticmethod
    def from_gnubg_xml(path: str | os.PathLike) -> MatchEquityTable:
        root = ET.parse(path).getroot()
        name = (root.findtext("info/name") or Path(path).stem).strip()

        def rows(tag: str) -> list[list[float]]:
            node = root.find(tag)
            if node is None:
                raise ValueError(f"{path} has no <{tag}>")
            return [[float(me.text) for me in row.findall("me")] for row in node.findall("row")]

        pre = np.array(rows("pre-crawford-table"), dtype=float)
        post_rows = rows("post-crawford-table")
        post = np.array(post_rows[0], dtype=float)
        if pre.shape[0] != pre.shape[1]:
            raise ValueError("pre-Crawford table must be square")
        return MatchEquityTable(name=name, pre=pre, post=post)

    @staticmethod
    @functools.cache
    def default() -> MatchEquityTable:
        path = find_gnubg_met("Kazaross-XG2.xml")
        if path is not None:
            return MatchEquityTable.from_gnubg_xml(path)
        return computed_met()


def find_gnubg_met(filename: str) -> Path | None:
    env = os.environ.get("ROBOTGAMMON_MET")
    if env and Path(env).exists():
        return Path(env)
    spec = importlib.util.find_spec("gnubg")
    if spec and spec.origin:
        cand = Path(spec.origin).parent / "data" / "met" / filename
        if cand.exists():
            return cand
    for base in ("/usr/share/gnubg/met", "/usr/local/share/gnubg/met", "/opt/homebrew/share/gnubg/met"):
        cand = Path(base) / filename
        if cand.exists():
            return cand
    return None


def _extrapolate(a: int, b: int) -> float:
    """Normal approximation for long matches: the leader's edge shrinks with sqrt(length)."""
    from math import erf, sqrt

    diff = b - a
    sigma = 2.3 * sqrt((a + b) / 2)
    return 0.5 * (1 + erf(diff / (sigma * sqrt(2))))


def computed_met(size: int = 25, gammon_rate: float = 0.26, free_drop: float = 0.0) -> MatchEquityTable:
    """A cubeless recursive table, my fallback when no gnubg MET is installed.

    Each game is worth 1 point, or 2 with probability `gammon_rate` (equal for both
    sides). Post-Crawford the trailer doubles every game, so games are worth 2 or 4.
    """
    g = gammon_rate
    # post[k]: trailer needs k+1, leader needs 1; trailer doubles immediately.
    post = np.zeros(size + 4)
    post[0] = 0.5
    for k in range(1, size + 4):
        # Trailer wins 2 points (or 4 with a gammon), leader wins the match on any win.
        def p(away: int) -> float:
            return 1.0 if away <= 0 else float(post[away - 1])

        post[k] = 0.5 * ((1 - g) * p(k + 1 - 2) + g * p(k + 1 - 4))
    post = post[:size]

    pre = np.zeros((size, size))

    def get(a: int, b: int, crawford_done: bool) -> float:
        if a <= 0:
            return 1.0
        if b <= 0:
            return 0.0
        if a == 1 and b == 1:
            return 0.5
        if crawford_done and a == 1:
            return 1.0 - post[b - 1]
        if crawford_done and b == 1:
            return float(post[a - 1])
        return float(pre[a - 1, b - 1])

    for total in range(2, 2 * size + 1):
        for a in range(1, size + 1):
            b = total - a
            if not 1 <= b <= size:
                continue
            if a == 1 and b == 1:
                pre[0, 0] = 0.5
                continue
            crawford_now = a == 1 or b == 1  # this game is the Crawford game
            win = (1 - g) * get(a - 1, b, crawford_now) + g * get(a - 2, b, crawford_now)
            lose = (1 - g) * get(a, b - 1, crawford_now) + g * get(a, b - 2, crawford_now)
            pre[a - 1, b - 1] = 0.5 * (win + lose)
    return MatchEquityTable(name=f"computed cubeless (g={gammon_rate})", pre=pre, post=post)


# ---------------------------------------------------------------------- conversions
def mwc_to_equity(mwc: float, lose_mwc: float, win_mwc: float) -> float:
    """Map a match winning chance onto the -1..+1 scale between losing and winning
    the current cube value (the usual normalisation for match play equities)."""
    if win_mwc == lose_mwc:
        return 0.0
    return 2.0 * (mwc - lose_mwc) / (win_mwc - lose_mwc) - 1.0


def equity_to_mwc(eq: float, lose_mwc: float, win_mwc: float) -> float:
    return lose_mwc + (eq + 1.0) / 2.0 * (win_mwc - lose_mwc)
