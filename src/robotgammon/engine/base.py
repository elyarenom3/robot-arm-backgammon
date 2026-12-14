"""What every engine (gnubg, wildbg, my own net, the heuristic fallback) has to provide.

All positions are from the point of view of the player on roll, as in robotgammon.core.
Probabilities are gnubg-style cumulative: win includes gammons and backgammons,
win_gammon includes backgammons, and the same on the losing side.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

from ..core.moves import Play
from ..core.position import Position


@dataclass(frozen=True)
class Probabilities:
    win: float
    win_gammon: float = 0.0
    win_backgammon: float = 0.0
    lose_gammon: float = 0.0
    lose_backgammon: float = 0.0

    @property
    def lose(self) -> float:
        return 1.0 - self.win

    @property
    def equity(self) -> float:
        """Cubeless money equity."""
        return (
            2.0 * self.win
            - 1.0
            + self.win_gammon
            + self.win_backgammon
            - self.lose_gammon
            - self.lose_backgammon
        )

    def flip(self) -> Probabilities:
        """The same outcome distribution seen by the other player."""
        return Probabilities(
            1.0 - self.win,
            self.lose_gammon,
            self.lose_backgammon,
            self.win_gammon,
            self.win_backgammon,
        )

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.win, self.win_gammon, self.win_backgammon, self.lose_gammon, self.lose_backgammon)

    @staticmethod
    def from_tuple(t) -> Probabilities:
        return Probabilities(*(float(x) for x in t[:5]))

    @staticmethod
    def certain(result_points: int, won: bool) -> Probabilities:
        """A finished game: result_points is 1, 2 or 3."""
        g = 1.0 if result_points >= 2 else 0.0
        bg = 1.0 if result_points >= 3 else 0.0
        return Probabilities(1.0, g, bg, 0.0, 0.0) if won else Probabilities(0.0, 0.0, 0.0, g, bg)


@dataclass
class CubeContext:
    """Cube and score from the point of view of the player on roll."""

    cube: int = 1
    owner: str = "centre"  # "centre", "me" or "opp"
    match_length: int = 0  # 0 = money
    my_score: int = 0
    opp_score: int = 0
    crawford: bool = False
    crawford_played: bool = False
    jacoby: bool = True
    cubeful: bool = True

    @property
    def is_money(self) -> bool:
        return self.match_length == 0

    @property
    def my_away(self) -> int:
        return self.match_length - self.my_score

    @property
    def opp_away(self) -> int:
        return self.match_length - self.opp_score

    def swapped(self) -> CubeContext:
        own = {"centre": "centre", "me": "opp", "opp": "me"}[self.owner]
        return CubeContext(
            self.cube, own, self.match_length, self.opp_score, self.my_score,
            self.crawford, self.crawford_played, self.jacoby, self.cubeful,
        )

    def can_double(self) -> bool:
        if self.crawford:
            return False
        return self.owner in ("centre", "me")


@dataclass
class MoveEval:
    play: Play
    equity: float  # for the player who moved, after the move (cubeful when the engine can)
    probs: Probabilities | None = None  # for the player who moved
    note: str = ""


@dataclass
class CubeDecision:
    no_double: float
    double_take: float
    double_pass: float = 1.0
    should_double: bool = False
    should_take: bool = True
    text: str = ""
    probs: Probabilities | None = None
    extra: dict = field(default_factory=dict)

    @property
    def optimal(self) -> float:
        if self.should_double:
            return min(self.double_take, self.double_pass)
        return self.no_double

    @staticmethod
    def from_equities(nd: float, dt: float, dp: float = 1.0, probs: Probabilities | None = None) -> CubeDecision:
        should_take = dt <= dp
        best_double = min(dt, dp)
        should_double = best_double > nd
        if should_double:
            text = "Double, take" if should_take else "Double, pass"
        else:
            if dt > dp:
                text = "Too good to double, pass"
            else:
                text = "No double, take"
        return CubeDecision(nd, dt, dp, should_double, should_take, text, probs)


class Engine(abc.ABC):
    name: str = "engine"

    @abc.abstractmethod
    def rank_plays(self, pos: Position, dice: tuple[int, int], ctx: CubeContext | None = None) -> list[MoveEval]:
        """All legal plays, best first."""

    @abc.abstractmethod
    def evaluate(self, pos: Position, ctx: CubeContext | None = None) -> Probabilities:
        """Outcome probabilities for the player on roll, before the dice are thrown."""

    def best_play(self, pos: Position, dice: tuple[int, int], ctx: CubeContext | None = None) -> MoveEval:
        return self.rank_plays(pos, dice, ctx)[0]

    def cube_decision(self, pos: Position, ctx: CubeContext) -> CubeDecision:
        """Should the player on roll double, and should the opponent take?

        The default uses my Janowski-style conversion of the cubeless evaluation.
        Engines with their own cube logic (gnubg, wildbg) override this.
        """
        from .cube import cube_decision_from_probs

        return cube_decision_from_probs(self.evaluate(pos, ctx), ctx, pos)

    def close(self) -> None:  # noqa: B027 - most engines hold nothing to release
        """Release sockets or processes. Optional."""
