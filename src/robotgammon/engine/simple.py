"""Engines that need nothing but numpy: a random player and a hand-tuned heuristic.

The heuristic is nowhere near gnubg, but it plays recognisable backgammon (makes points,
avoids leaving shots, races when ahead), which is all I need for the simulated human in
robot-free tests, for smoke-testing the TD trainer and for running the rig when gnubg
is not installed.
"""

from __future__ import annotations

import math
import random

from ..core.moves import legal_plays
from ..core.position import BAR, NUM_POINTS, Position
from .base import CubeContext, Engine, MoveEval, Probabilities


def _shots_on(blot_idx: int, attacker: tuple[int, ...]) -> int:
    """Rough count of rolls (out of 36) that hit a blot at index blot_idx of the defender.

    The attacker moves towards the defender's higher points, so a hitter d pips away
    sits at defender index blot_idx - d, which is attacker index 23 - (blot_idx - d).
    A checker on the attacker's bar enters with die d onto defender index d - 1.
    Direct shots count 11, indirect ones (7..12 away) 2; that is crude but monotone.
    """
    shots = 0
    for d in range(1, 13):
        src = blot_idx - d
        if src >= 0:
            if attacker[NUM_POINTS - 1 - src] > 0:
                shots += 11 if d <= 6 else 2
        else:
            if src == -1 and attacker[BAR] > 0:
                shots += 11 if d <= 6 else 2
            break
    return min(shots, 36)


def heuristic_probs(pos: Position) -> Probabilities:
    me, opp = pos.me, pos.opp
    if pos.my_off == 15:
        return Probabilities.certain(int(pos.result_for_winner(True)), True)
    if pos.opp_off == 15:
        return Probabilities.certain(int(pos.result_for_winner(False)), False)
    my_pips, opp_pips = pos.pips()
    total = my_pips + opp_pips
    race = (opp_pips - my_pips + 4) / max(8.0, math.sqrt(total) * 1.6)
    score = race
    if not pos.is_race():
        my_blot_risk = sum(_shots_on(i, opp) for i in range(NUM_POINTS) if me[i] == 1) / 36.0
        opp_blot_risk = sum(_shots_on(i, me) for i in range(NUM_POINTS) if opp[i] == 1) / 36.0
        my_home = sum(1 for i in range(6) if me[i] >= 2)
        opp_home = sum(1 for i in range(6) if opp[i] >= 2)
        my_anchor = sum(1 for i in range(18, 24) if me[i] >= 2)

        def prime(side: tuple[int, ...]) -> int:
            best = run = 0
            for i in range(NUM_POINTS):
                run = run + 1 if side[i] >= 2 else 0
                best = max(best, run)
            return best

        score += (
            -0.45 * my_blot_risk
            + 0.35 * opp_blot_risk
            + 0.18 * (my_home - opp_home)
            + 0.15 * (prime(me) - prime(opp))
            + 0.12 * my_anchor
            - 0.55 * me[BAR]
            + 0.55 * opp[BAR]
        )
    win = 1.0 / (1.0 + math.exp(-score))
    gammonish = 0.0 if pos.is_race() and pos.opp_off > 0 else 0.25
    wg = win * gammonish * max(0.0, min(1.0, (opp_pips - 100) / 120.0 + (0.3 if opp[BAR] else 0)))
    lg = (1 - win) * gammonish * max(0.0, min(1.0, (my_pips - 100) / 120.0 + (0.3 if me[BAR] else 0)))
    if pos.opp_off > 0:
        wg = 0.0
    if pos.my_off > 0:
        lg = 0.0
    return Probabilities(win, wg, wg * 0.05, lg, lg * 0.05)


class HeuristicEngine(Engine):
    name = "heuristic"

    def __init__(self, noise: float = 0.0, seed: int | None = None):
        self.noise = noise
        self.rng = random.Random(seed)

    def evaluate(self, pos: Position, ctx: CubeContext | None = None) -> Probabilities:
        return heuristic_probs(pos)

    def rank_plays(self, pos: Position, dice: tuple[int, int], ctx: CubeContext | None = None) -> list[MoveEval]:
        out = []
        for play in legal_plays(pos, *dice):
            after = play.result
            if after.my_off == 15:
                probs = Probabilities.certain(int(after.result_for_winner(True)), True)
            else:
                probs = heuristic_probs(after.swap()).flip()
            eq = probs.equity + (self.rng.gauss(0, self.noise) if self.noise else 0.0)
            out.append(MoveEval(play, eq, probs))
        out.sort(key=lambda m: -m.equity)
        return out


class RandomEngine(Engine):
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def evaluate(self, pos: Position, ctx: CubeContext | None = None) -> Probabilities:
        return Probabilities(0.5)

    def rank_plays(self, pos: Position, dice: tuple[int, int], ctx: CubeContext | None = None) -> list[MoveEval]:
        plays = legal_plays(pos, *dice)
        self.rng.shuffle(plays)
        return [MoveEval(p, 0.0) for p in plays]
