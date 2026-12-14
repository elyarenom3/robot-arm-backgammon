"""Engine versus engine with duplicate (paired) dice.

Every dice sequence is played twice with the engines swapping seats, so luck mostly
cancels and a few thousand games say what tens of thousands of unpaired games would.
I report points per game for engine A with a bootstrap interval over pairs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..core.match import MatchState
from ..core.position import Color
from ..engine.base import Engine
from ..play.players import EnginePlayer, ScriptedDice
from ..play.runner import play_game, play_match
from .stats import bootstrap_ci


@dataclass
class DuelResult:
    a: str
    b: str
    pair_scores: list[float] = field(default_factory=list)  # A's points over both games of a pair
    games: int = 0
    gammons: int = 0

    def summary(self) -> str:
        mean, lo, hi = bootstrap_ci([s / 2 for s in self.pair_scores])
        return (
            f"{self.a} vs {self.b}: {mean:+.3f} ppg for {self.a} "
            f"(95% CI {lo:+.3f}..{hi:+.3f}) over {self.games} games, {self.gammons} gammons+"
        )

    @property
    def ppg(self) -> float:
        return bootstrap_ci([s / 2 for s in self.pair_scores])[0]


def duel(
    a: Engine,
    b: Engine,
    games: int = 200,
    length: int = 0,
    seed: int = 0,
    use_cube: bool = True,
    rolls_per_game: int = 400,
) -> DuelResult:
    if games % 2:
        games += 1
    res = DuelResult(a.name, b.name)
    pa, pb = EnginePlayer(a, use_cube=use_cube), EnginePlayer(b, use_cube=use_cube)
    master = random.Random(seed)
    for _ in range(games // 2):
        rng = random.Random(master.getrandbits(64))
        rolls = [(rng.randint(1, 6), rng.randint(1, 6)) for _ in range(rolls_per_game)]
        pair = 0.0
        for a_color in (Color.WHITE, Color.BLACK):
            white, black = (pa, pb) if a_color is Color.WHITE else (pb, pa)
            dice = ScriptedDice(rolls, fallback_seed=rng.getrandbits(32))
            if length == 0:
                # Jacoby only makes sense with a cube; cubeless games count gammons fully.
                match = MatchState(length=0, jacoby=use_cube, use_cube=use_cube)
                g = play_game(match, white, black, dice)
                pts = g.points if g.winner is a_color else -g.points
                res.gammons += int(g.result is not None and int(g.result) >= 2)
            else:
                m = play_match(length, white, black, dice, use_cube=use_cube)
                pts = 1 if m.winner() is a_color else -1
            pair += pts
            res.games += 1
        res.pair_scores.append(pair)
    return res
