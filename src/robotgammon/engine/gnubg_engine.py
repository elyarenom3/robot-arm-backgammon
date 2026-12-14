"""GNU Backgammon through its Python bindings (`pip install gnubg`).

This is the robot's live opponent brain. I play checkers at 3-ply with gnubg's move
filters (prune) on, which takes well under a second for most positions, and cube
decisions at 3-ply too. Everything is cubeful and uses gnubg's own MET in match play.

gnubg is not thread safe, so every call goes through one lock. Its board is a pair of
25-tuples (opponent, player on roll), which is exactly my Position with the sides
swapped, and its move tuples are 1-based with 25 for the bar and 0 for off.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from ..core.moves import Play, legal_plays
from ..core.notation import apply_segments
from ..core.position import Position
from .base import CubeContext, CubeDecision, Engine, MoveEval, Probabilities

_LOCK = threading.RLock()
_INITIALISED = False


def _gnubg():
    global _INITIALISED
    import gnubg  # noqa: PLC0415 - optional dependency

    with _LOCK:
        if not _INITIALISED:
            gnubg.command("set display off")
            gnubg.command("new session")
            _INITIALISED = True
    return gnubg


@dataclass
class GnubgSettings:
    checker_plies: int = 3
    cube_plies: int = 3
    prune: bool = True
    noise: float = 0.0  # >0 makes gnubg deliberately weaker (handy for a gentler opponent)
    top_k_probs: int = 5  # how many of the best moves get full outcome probabilities


class GnubgEngine(Engine):
    def __init__(self, settings: GnubgSettings | None = None):
        self.settings = settings or GnubgSettings()
        self.g = _gnubg()
        self.name = f"gnubg-{self.settings.checker_plies}ply"

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def board(pos: Position) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (tuple(pos.opp), tuple(pos.me))

    def cubeinfo(self, ctx: CubeContext | None):
        ctx = ctx or CubeContext()
        owner = {"centre": -1, "me": 1, "opp": 0}[ctx.owner]
        # I always put the player on roll in gnubg's slot 1.
        return self.g.cubeinfo(
            cube=ctx.cube,
            cubeowner=owner,
            move=1,
            matchto=ctx.match_length,
            score=(ctx.opp_score, ctx.my_score),
            crawford=int(ctx.crawford),
            jacoby=int(ctx.jacoby and ctx.is_money),
        )

    def evalcontext(self, plies: int, cubeful: bool = True):
        s = self.settings
        return self.g.evalcontext(int(cubeful), plies, int(s.noise == 0.0), int(s.prune), float(s.noise))

    @staticmethod
    def _play_from_tuple(pos: Position, dice: tuple[int, int], mv: tuple[int, ...], plays: list[Play]) -> Play:
        segs = [(mv[i], mv[i + 1], False) for i in range(0, len(mv), 2)]
        target = apply_segments(pos, segs)
        for p in plays:
            if p.result == target:
                return p
        raise RuntimeError(f"gnubg move {mv} does not match my move generator for {dice}")

    # ------------------------------------------------------------------ Engine API
    def rank_plays(self, pos: Position, dice: tuple[int, int], ctx: CubeContext | None = None) -> list[MoveEval]:
        plays = legal_plays(pos, *dice)
        if len(plays) == 1:
            p = plays[0]
            return [MoveEval(p, self._after_equity(p.result, ctx), self._after_probs(p.result, ctx), "forced")]
        with _LOCK:
            ci = self.cubeinfo(ctx)
            ec = self.evalcontext(self.settings.checker_plies, ctx.cubeful if ctx else True)
            ranked = self.g.findbestmoves(self.board(pos), ci, ec, tuple(dice))
        out: list[MoveEval] = []
        for i, r in enumerate(ranked):
            play = self._play_from_tuple(pos, dice, r["move"], plays)
            probs = self._after_probs(play.result, ctx) if i < self.settings.top_k_probs else None
            out.append(MoveEval(play, float(r["score"]), probs))
        return out

    def _after_probs(self, after: Position, ctx: CubeContext | None) -> Probabilities | None:
        if after.my_off == 15:
            return Probabilities.certain(int(after.result_for_winner(True)), True)
        opp_ctx = (ctx or CubeContext()).swapped()
        with _LOCK:
            ec = self.evalcontext(min(self.settings.checker_plies, 2), cubeful=False)
            out = self.g.evaluate(self.board(after.swap()), self.cubeinfo(opp_ctx), ec)
        return Probabilities.from_tuple(out).flip()

    def _after_equity(self, after: Position, ctx: CubeContext | None) -> float:
        p = self._after_probs(after, ctx)
        return p.equity if p else 0.0

    def evaluate(self, pos: Position, ctx: CubeContext | None = None) -> Probabilities:
        with _LOCK:
            ec = self.evalcontext(self.settings.checker_plies, cubeful=False)
            out = self.g.evaluate(self.board(pos), self.cubeinfo(ctx), ec)
        return Probabilities.from_tuple(out)

    def cube_decision(self, pos: Position, ctx: CubeContext) -> CubeDecision:
        with _LOCK:
            ci = self.cubeinfo(ctx)
            ec = self.evalcontext(self.settings.cube_plies, cubeful=True)
            optimal, nd, dt, dp, code, text = self.g.cfevaluate(self.board(pos), ci, ec)
            probs = Probabilities.from_tuple(self.g.evaluate(self.board(pos), ci, ec))
        d = CubeDecision.from_equities(float(nd), float(dt), float(dp), probs)
        # I trust gnubg's own verdict over my threshold logic (it knows about
        # "too good" and dead cubes), and keep its text for the side screen.
        # Its texts look like "No double, take", "Redouble, pass", "Too good to double, pass".
        t = str(text).strip().lower()
        d.should_double = t.startswith("double") or t.startswith("redouble")
        d.should_take = not t.endswith("pass")
        d.text = str(text)
        d.extra = {"code": int(code), "optimal": float(optimal)}
        if not ctx.can_double():
            d.should_double = False
        return d

    def cubeless_equity(self, pos: Position, plies: int = 0) -> float:
        with _LOCK:
            ec = self.evalcontext(plies, cubeful=False)
            return float(self.g.evaluate(self.board(pos), self.cubeinfo(None), ec)[5])
