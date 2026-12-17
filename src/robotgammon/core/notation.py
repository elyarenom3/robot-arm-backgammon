"""Move notation in the usual gnubg/XG style: "24/18 13/11*", "bar/22", "6/off", "8/5(2)",
"24/21*/16".

Formatting joins submoves made by the same checker into one chain and only prints the
intermediate points where something was hit. Parsing goes the other way and then
matches the result against the legal plays, so anything the parser accepts is legal.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from .moves import BAR_POINT, OFF, Play, SubMove, legal_plays
from .position import BAR, NUM_POINTS, Position


class IllegalMoveError(ValueError):
    pass


def _pt(p: int) -> str:
    if p == BAR_POINT:
        return "bar"
    if p == OFF:
        return "off"
    return str(p)


def format_play(submoves: Sequence[SubMove]) -> str:
    if not submoves:
        return "(no move)"
    # Build chains: a chain is [start, (point, hit), (point, hit), ...].
    chains: list[list] = []
    for sm in submoves:
        for ch in chains:
            if ch[-1][0] == sm.src and sm.src not in (OFF,):
                ch.append((sm.dst, sm.hit))
                break
        else:
            chains.append([(sm.src, False), (sm.dst, sm.hit)])

    def render(ch: list) -> str:
        parts = [_pt(ch[0][0])]
        for k, (p, hit) in enumerate(ch[1:], start=1):
            last = k == len(ch) - 1
            if hit or last:
                parts.append(_pt(p) + ("*" if hit else ""))
        return "/".join(parts)

    rendered = sorted(
        ((ch[0][0], ch[-1][0], render(ch)) for ch in chains),
        key=lambda t: (-t[0], -t[1]),
    )
    counts: dict[str, int] = {}
    order: list[str] = []
    for _, _, text in rendered:
        if text not in counts:
            order.append(text)
            counts[text] = 0
        counts[text] += 1
    return " ".join(t if counts[t] == 1 else f"{t}({counts[t]})" for t in order)


_TOKEN = re.compile(r"^(?P<body>[^()]+)(?:\((?P<n>\d)\))?$")


def _parse_point(s: str) -> tuple[int, bool]:
    s = s.strip().lower()
    hit = s.endswith("*")
    s = s.rstrip("*")
    if s in ("bar", "b", "25"):
        return BAR_POINT, hit
    if s in ("off", "o", "0"):
        return OFF, hit
    try:
        p = int(s)
    except ValueError:
        raise IllegalMoveError(f"cannot read {s!r}, I need something like 24/18 13/11") from None
    if not 1 <= p <= NUM_POINTS:
        raise IllegalMoveError(f"bad point {s!r}")
    return p, hit


def parse_segments(text: str) -> list[tuple[int, int, bool]]:
    """Split "24/21*/16 8/5(2)" into [(24, 21, True), (21, 16, False), (8, 5, False), (8, 5, False)]."""
    segs: list[tuple[int, int, bool]] = []
    for tok in text.replace(",", " ").split():
        m = _TOKEN.match(tok)
        if not m:
            raise IllegalMoveError(f"cannot read {tok!r}")
        pts = [_parse_point(x) for x in m.group("body").split("/")]
        if len(pts) < 2:
            raise IllegalMoveError(f"{tok!r} needs a from and a to")
        reps = int(m.group("n") or 1)
        for _ in range(reps):
            for (a, _), (b, hit) in zip(pts, pts[1:]):
                segs.append((a, b, hit))
    return segs


def apply_segments(pos: Position, segs: Iterable[tuple[int, int, bool]]) -> Position:
    """Move checkers along the segments without checking dice. Hits happen wherever a
    segment ends on a lone opposing checker."""
    me = list(pos.me)
    opp = list(pos.opp)
    for a, b, _ in segs:
        si = BAR if a == BAR_POINT else a - 1
        if me[si] <= 0:
            raise IllegalMoveError(f"no checker on {_pt(a)}")
        me[si] -= 1
        if b != OFF:
            di = b - 1
            oi = NUM_POINTS - 1 - di
            if opp[oi] >= 2:
                raise IllegalMoveError(f"point {b} is blocked")
            if opp[oi] == 1:
                opp[oi] = 0
                opp[BAR] += 1
            me[di] += 1
    return Position(tuple(me), tuple(opp))


def parse_play(pos: Position, d1: int, d2: int, text: str) -> Play:
    """Turn a move string into the legal play it describes, or raise IllegalMoveError."""
    plays = legal_plays(pos, d1, d2)
    t = text.strip().lower()
    if t in ("", "-", "(no move)", "no move", "pass", "dance"):
        for p in plays:
            if not p.submoves:
                return p
        raise IllegalMoveError("a move is possible, so passing is illegal")
    target = apply_segments(pos, parse_segments(t))
    for p in plays:
        if p.result == target:
            return p
    raise IllegalMoveError(f"{text!r} is not legal with {d1}-{d2}")
