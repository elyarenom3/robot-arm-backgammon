"""Players and dice sources for running whole games and matches.

The robot is just an EnginePlayer whose moves happen to be executed by an arm, and the
human at the table is a player whose moves come from the camera. Keeping that boundary
here means the same match runner drives terminal games, engine benchmarks, the
simulator and the real rig.
"""

from __future__ import annotations

import abc
import random
from collections.abc import Iterable, Iterator

from ..core.game import Game
from ..core.moves import Play
from ..core.position import Color
from ..engine.base import CubeContext, CubeDecision, Engine, MoveEval


def cube_context(game: Game, color: Color) -> CubeContext:
    """The cube and score as `color` sees them."""
    m = game.match
    owner = "centre" if game.cube.owner is None else ("me" if game.cube.owner is color else "opp")
    return CubeContext(
        cube=game.cube.value,
        owner=owner,
        match_length=m.length,
        my_score=m.score[color],
        opp_score=m.score[color.other],
        crawford=m.crawford_game,
        crawford_played=m.crawford_played,
        jacoby=m.jacoby,
        cubeful=m.use_cube,
    )


class Player(abc.ABC):
    name = "player"

    def should_double(self, game: Game) -> bool:
        return False

    def should_take(self, game: Game) -> bool:
        return True

    @abc.abstractmethod
    def choose_play(self, game: Game) -> Play:
        """Pick one of game.legal_plays()."""

    def notify(self, event: str, game: Game, **info) -> None:  # noqa: B027 - optional hook
        """Called after every action. Players that talk or log can override it."""


class EnginePlayer(Player):
    def __init__(self, engine: Engine, name: str | None = None, use_cube: bool = True):
        self.engine = engine
        self.name = name or engine.name
        self.use_cube = use_cube
        self.last_ranking: list[MoveEval] = []
        self.last_cube: CubeDecision | None = None

    def should_double(self, game: Game) -> bool:
        if not self.use_cube:
            return False
        ctx = cube_context(game, game.turn)
        if not ctx.can_double():
            return False
        self.last_cube = self.engine.cube_decision(game.position(), ctx)
        return self.last_cube.should_double

    def should_take(self, game: Game) -> bool:
        doubler = game.cube.offered_by
        ctx = cube_context(game, doubler)
        self.last_cube = self.engine.cube_decision(game.position(doubler), ctx)
        return self.last_cube.should_take

    def choose_play(self, game: Game) -> Play:
        ctx = cube_context(game, game.turn)
        self.last_ranking = self.engine.rank_plays(game.position(), game.dice, ctx)
        return self.last_ranking[0].play


# ---------------------------------------------------------------------- dice
class DiceSource(abc.ABC):
    @abc.abstractmethod
    def roll(self) -> tuple[int, int]: ...

    def opening(self) -> tuple[int, int]:
        """One die each for White and Black, re-rolled on ties."""
        while True:
            a, b = self.roll()
            if a != b:
                return a, b


class RandomDice(DiceSource):
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.history: list[tuple[int, int]] = []

    def roll(self) -> tuple[int, int]:
        r = (self.rng.randint(1, 6), self.rng.randint(1, 6))
        self.history.append(r)
        return r


class ScriptedDice(DiceSource):
    """Replays a fixed sequence, which is how I give both seats the same dice."""

    def __init__(self, rolls: Iterable[tuple[int, int]], fallback_seed: int = 0):
        self._it: Iterator[tuple[int, int]] = iter(rolls)
        self._fallback = random.Random(fallback_seed)

    def roll(self) -> tuple[int, int]:
        try:
            return next(self._it)
        except StopIteration:
            return (self._fallback.randint(1, 6), self._fallback.randint(1, 6))
