"""Backgammon positions.

I store a position the way gnubg does internally, relative to the player on roll:

    me[i]   checkers of the player on roll on *their* point i+1  (i = 0..23)
    me[24]  checkers of the player on roll on the bar
    opp[i]  checkers of the opponent on *their* point i+1
    opp[24] checkers of the opponent on the bar

My point p is the opponent's point 25 - p. Borne-off checkers are implied: 15 minus
what is on the board and bar. Positions are immutable and hashable, so the move
generator can deduplicate plays by their resulting position.

For the physical board I also need an absolute view, so there is a small Color enum
and helpers that number points from White's side (White moves 24 -> 1, Black 1 -> 24).
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass

NUM_POINTS = 24
BAR = 24
CHECKERS_PER_SIDE = 15


class Color(enum.IntEnum):
    WHITE = 0
    BLACK = 1

    @property
    def other(self) -> Color:
        return Color.BLACK if self is Color.WHITE else Color.WHITE

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.name.lower()


class GameResult(enum.IntEnum):
    """Points multiplier of a finished game (before the cube)."""

    SINGLE = 1
    GAMMON = 2
    BACKGAMMON = 3


INITIAL_SIDE: tuple[int, ...] = tuple(
    {5: 5, 7: 3, 12: 5, 23: 2}.get(i, 0) for i in range(25)
)


@dataclass(frozen=True, slots=True)
class Position:
    me: tuple[int, ...]
    opp: tuple[int, ...]

    # ------------------------------------------------------------------ builders
    @staticmethod
    def initial() -> Position:
        return Position(INITIAL_SIDE, INITIAL_SIDE)

    @staticmethod
    def from_points(me: dict[int, int], opp: dict[int, int]) -> Position:
        """Build from {point: count} dicts in each side's own numbering (25 = bar)."""
        a = [0] * 25
        b = [0] * 25
        for p, n in me.items():
            a[_point_index(p)] += n
        for p, n in opp.items():
            b[_point_index(p)] += n
        pos = Position(tuple(a), tuple(b))
        pos.validate()
        return pos

    @staticmethod
    def from_signed(counts: Sequence[int], my_bar: int = 0, opp_bar: int = 0) -> Position:
        """Build from 24 signed counts indexed by *my* point number 1..24 (index 0 = point 1).

        Positive numbers are my checkers, negative the opponent's. This is the layout
        wildbg and most GUIs use.
        """
        if len(counts) != NUM_POINTS:
            raise ValueError("need 24 signed counts")
        me = [0] * 25
        opp = [0] * 25
        for i, c in enumerate(counts):
            if c > 0:
                me[i] = c
            elif c < 0:
                opp[NUM_POINTS - 1 - i] = -c
        me[BAR] = my_bar
        opp[BAR] = opp_bar
        pos = Position(tuple(me), tuple(opp))
        pos.validate()
        return pos

    # ------------------------------------------------------------------ queries
    def validate(self) -> None:
        if len(self.me) != 25 or len(self.opp) != 25:
            raise ValueError("each side needs 25 entries (24 points + bar)")
        for side, name in ((self.me, "me"), (self.opp, "opp")):
            if any(n < 0 for n in side):
                raise ValueError(f"negative checker count for {name}")
            if sum(side) > CHECKERS_PER_SIDE:
                raise ValueError(f"{name} has more than 15 checkers")
        for i in range(NUM_POINTS):
            if self.me[i] and self.opp[NUM_POINTS - 1 - i]:
                raise ValueError(f"both sides occupy my point {i + 1}")

    @property
    def my_off(self) -> int:
        return CHECKERS_PER_SIDE - sum(self.me)

    @property
    def opp_off(self) -> int:
        return CHECKERS_PER_SIDE - sum(self.opp)

    def swap(self) -> Position:
        """The same position seen by the other player."""
        return Position(self.opp, self.me)

    def pips(self) -> tuple[int, int]:
        """(my pip count, opponent pip count). Bar counts as 25."""
        return (
            sum(n * (i + 1) for i, n in enumerate(self.me)),
            sum(n * (i + 1) for i, n in enumerate(self.opp)),
        )

    def is_race(self) -> bool:
        """True once no further contact is possible."""
        my_back = max((i for i in range(25) if self.me[i]), default=-1)
        opp_back = max((i for i in range(25) if self.opp[i]), default=-1)
        if my_back < 0 or opp_back < 0:
            return True
        # My rearmost checker is at my index a; the opponent's rearmost at their index b,
        # which is my index 23 - b. They can still meet while a > 23 - b.
        return opp_back + my_back < NUM_POINTS

    def is_over(self) -> bool:
        return self.my_off == CHECKERS_PER_SIDE or self.opp_off == CHECKERS_PER_SIDE

    def result_for_winner(self, winner_is_me: bool) -> GameResult:
        """Single, gammon or backgammon, for whoever has borne off all 15."""
        loser = self.opp if winner_is_me else self.me
        loser_off = CHECKERS_PER_SIDE - sum(loser)
        if loser_off > 0:
            return GameResult.SINGLE
        # Backgammon: loser still has a checker on the bar or in the winner's home board.
        # The winner's home board is the loser's points 19..24 (indices 18..23), plus bar.
        if loser[BAR] > 0 or any(loser[i] for i in range(18, 24)):
            return GameResult.BACKGAMMON
        return GameResult.GAMMON

    def to_signed(self) -> list[int]:
        """24 signed counts from my point of view (inverse of from_signed)."""
        out = [0] * NUM_POINTS
        for i in range(NUM_POINTS):
            out[i] = self.me[i] - self.opp[NUM_POINTS - 1 - i]
        return out

    def key(self) -> tuple[int, ...]:
        return self.me + self.opp

    def __str__(self) -> str:
        return render_ascii(self)


def _point_index(p: int) -> int:
    if p == 25:
        return BAR
    if not 1 <= p <= NUM_POINTS:
        raise ValueError(f"bad point {p}")
    return p - 1


def render_ascii(pos: Position, me_char: str = "X", opp_char: str = "O") -> str:
    """A small text board from the point of view of the player on roll (X)."""
    signed = pos.to_signed()

    def cell(point: int) -> str:
        c = signed[point - 1]
        if c == 0:
            return " . "
        ch = me_char if c > 0 else opp_char
        return f"{abs(c):>2}{ch}"

    top = " ".join(cell(p) for p in range(13, 19)) + " | " + " ".join(cell(p) for p in range(19, 25))
    bot = " ".join(cell(p) for p in range(12, 6, -1)) + " | " + " ".join(cell(p) for p in range(6, 0, -1))
    nums_top = " ".join(f"{p:>3}" for p in range(13, 19)) + " | " + " ".join(f"{p:>3}" for p in range(19, 25))
    nums_bot = " ".join(f"{p:>3}" for p in range(12, 6, -1)) + " | " + " ".join(f"{p:>3}" for p in range(6, 0, -1))
    my_pips, opp_pips = pos.pips()
    lines = [
        nums_top,
        top,
        f"bar {me_char}:{pos.me[BAR]} {opp_char}:{pos.opp[BAR]}    off {me_char}:{pos.my_off} {opp_char}:{pos.opp_off}",
        bot,
        nums_bot,
        f"pips {me_char}:{my_pips} {opp_char}:{opp_pips}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------- absolute view
def absolute_counts(white: Sequence[int], black: Sequence[int]) -> list[int]:
    """24 signed counts indexed by White's point number - 1 (White positive).

    `white` and `black` are each side's own 25-entry arrays. Black's point q is White's
    point 25 - q, so Black's index j lands at White index 23 - j.
    """
    out = [0] * NUM_POINTS
    for i in range(NUM_POINTS):
        out[i] += white[i]
        out[NUM_POINTS - 1 - i] -= black[i]
    return out


def position_for(color: Color, white: Sequence[int], black: Sequence[int]) -> Position:
    if color is Color.WHITE:
        return Position(tuple(white), tuple(black))
    return Position(tuple(black), tuple(white))


def to_absolute_point(color: Color, point: int) -> int:
    """Convert `color`'s own point number (1..24) to White's numbering."""
    if point in (0, 25):
        return point
    return point if color is Color.WHITE else 25 - point
