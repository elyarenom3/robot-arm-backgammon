"""Legal move generation, the reference implementation.

Everything is from the point of view of the player on roll. A *submove* moves one
checker by one die: `src` is 1..24 or 25 for the bar, `dst` is 1..24 or 0 for off.
A *play* is the whole turn: up to four submoves plus the position it leads to.

Rules I implement (and test against gnubg):
  * checkers on the bar must enter first, onto my point 25 - die;
  * a point with two or more opposing checkers is blocked, a single one is hit;
  * bearing off needs every checker in my home board (points 1..6) and none on the bar;
    a die larger than the highest occupied point can bear off from that highest point;
  * use as many dice as possible; if only one die of a non-double can be used, it has
    to be the larger one when that is possible.

Plays are deduplicated by resulting position, which is also what gnubg and wildbg list.
This module is plain Python on purpose: it is the source of truth that the fast
numba generator in robotgammon.td.fastmoves is checked against.
"""

from __future__ import annotations

from dataclasses import dataclass

from .position import BAR, NUM_POINTS, Position

OFF = 0
BAR_POINT = 25

# The 21 distinct rolls with their probability weight out of 36.
ALL_ROLLS: tuple[tuple[int, int, int], ...] = tuple(
    (d1, d2, 1 if d1 == d2 else 2) for d1 in range(1, 7) for d2 in range(d1, 7)
)


@dataclass(frozen=True, slots=True)
class SubMove:
    src: int  # 25 = bar
    dst: int  # 0 = off
    hit: bool = False

    @property
    def die(self) -> int:
        return self.src - self.dst  # only exact for non bear-off moves; see Play.dice_used

    def __str__(self) -> str:
        a = "bar" if self.src == BAR_POINT else str(self.src)
        b = "off" if self.dst == OFF else str(self.dst)
        return f"{a}/{b}{'*' if self.hit else ''}"


@dataclass(frozen=True, slots=True)
class Play:
    submoves: tuple[SubMove, ...]
    dice_used: tuple[int, ...]
    result: Position

    @property
    def hits(self) -> int:
        return sum(1 for s in self.submoves if s.hit)

    def __str__(self) -> str:
        from .notation import format_play

        return format_play(self.submoves)


# ---------------------------------------------------------------------- single steps
def _single_moves(me: list[int], opp: list[int], die: int) -> list[tuple[int, int, bool]]:
    """All (src_index, dst_index_or_-1, hit) for one die. Indices are 0-based, 24 = bar,
    -1 = off."""
    out: list[tuple[int, int, bool]] = []
    if me[BAR]:
        dst = NUM_POINTS - die  # my point 25 - die -> index 24 - die
        opp_n = opp[NUM_POINTS - 1 - dst]
        if opp_n < 2:
            out.append((BAR, dst, opp_n == 1))
        return out

    # Can I bear off? All checkers in indices 0..5.
    highest = -1
    for i in range(NUM_POINTS - 1, -1, -1):
        if me[i]:
            highest = i
            break
    can_bear_off = highest < 6

    for i in range(highest, -1, -1):
        if not me[i]:
            continue
        dst = i - die
        if dst >= 0:
            opp_n = opp[NUM_POINTS - 1 - dst]
            if opp_n < 2:
                out.append((i, dst, opp_n == 1))
        elif can_bear_off:
            # Exact bear-off (dst == -1) or a bigger die from the highest point.
            if dst == -1 or i == highest:
                out.append((i, -1, False))
    return out


def _apply(me: list[int], opp: list[int], src: int, dst: int, hit: bool) -> tuple[list[int], list[int]]:
    me2 = me.copy()
    me2[src] -= 1
    if dst >= 0:
        me2[dst] += 1
    if hit:
        opp2 = opp.copy()
        opp2[NUM_POINTS - 1 - dst] -= 1
        opp2[BAR] += 1
        return me2, opp2
    return me2, opp


def _to_submove(src: int, dst: int, hit: bool) -> SubMove:
    return SubMove(src + 1 if src != BAR else BAR_POINT, dst + 1 if dst >= 0 else OFF, hit)


# ---------------------------------------------------------------------- whole plays
def legal_plays(pos: Position, d1: int, d2: int) -> list[Play]:
    """Every legal play for the roll, one per distinct resulting position.

    If nothing can be played the list holds a single empty play (the position is
    unchanged), which keeps callers simple: there is always something to choose.
    """
    if not (1 <= d1 <= 6 and 1 <= d2 <= 6):
        raise ValueError(f"bad dice {d1}-{d2}")
    orders = [(d1,) * 4] if d1 == d2 else [(d1, d2), (d2, d1)]

    # Breadth-first by number of dice used. frontier maps a position key to
    # (me, opp, submoves, dice_used) for the first path that reached it.
    best_depth = 0
    leaves: dict[tuple[int, ...], tuple[list[int], list[int], tuple[SubMove, ...], tuple[int, ...]]] = {}
    start_key = pos.me + pos.opp
    leaves[start_key] = (list(pos.me), list(pos.opp), (), ())

    for order in orders:
        frontier = {start_key: (list(pos.me), list(pos.opp), (), ())}
        depth = 0
        for die in order:
            nxt: dict = {}
            for me, opp, subs, used in frontier.values():
                for src, dst, hit in _single_moves(me, opp, die):
                    me2, opp2 = _apply(me, opp, src, dst, hit)
                    key = tuple(me2) + tuple(opp2)
                    if key not in nxt:
                        nxt[key] = (me2, opp2, subs + (_to_submove(src, dst, hit),), used + (die,))
            if not nxt:
                break
            frontier = nxt
            depth += 1
        if depth > best_depth:
            best_depth = depth
            leaves = dict(frontier)
        elif depth == best_depth and depth > 0:
            for k, v in frontier.items():
                leaves.setdefault(k, v)

    if best_depth == 1 and d1 != d2:
        big = max(d1, d2)
        with_big = {k: v for k, v in leaves.items() if v[3] == (big,)}
        if with_big:
            leaves = with_big

    return [
        Play(subs, used, Position(tuple(me), tuple(opp)))
        for me, opp, subs, used in leaves.values()
    ]


def legal_results(pos: Position, d1: int, d2: int) -> set[Position]:
    return {p.result for p in legal_plays(pos, d1, d2)}


def can_move(pos: Position, d1: int, d2: int) -> bool:
    plays = legal_plays(pos, d1, d2)
    return bool(plays[0].submoves)


def is_legal_result(pos: Position, d1: int, d2: int, result: Position) -> bool:
    return result in legal_results(pos, d1, d2)
