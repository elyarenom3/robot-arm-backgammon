"""Error rate of an engine's checker play, scored by a stronger reference engine.

For every unforced checker decision the engine makes I ask the reference (gnubg at
2-4 ply) for the equity of its own best play and of the play that was chosen. The
error rate in millipoints per decision (mEMG style) is 1000 x mean equity loss, and an
approximate XG-style PR is half that, which matches how gnubg's maintainers relate the
two (PR = 500 x loss per unforced decision).

The same code scores the human after a game: feed it the human's decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.game import ActionKind, Game
from ..core.moves import legal_plays
from ..engine.base import CubeContext, Engine
from ..play.players import cube_context


@dataclass
class Decision:
    position_id: str
    dice: tuple[int, int]
    chosen: str
    best: str
    loss: float  # equity lost vs the reference's best play, >= 0


@dataclass
class ErrorReport:
    decisions: list[Decision] = field(default_factory=list)

    @property
    def unforced(self) -> int:
        return len(self.decisions)

    @property
    def total_loss(self) -> float:
        return sum(d.loss for d in self.decisions)

    @property
    def error_rate_memg(self) -> float:
        return 1000.0 * self.total_loss / self.unforced if self.unforced else 0.0

    @property
    def approx_pr(self) -> float:
        return self.error_rate_memg / 2.0

    def blunders(self, k: int = 3) -> list[Decision]:
        return sorted(self.decisions, key=lambda d: -d.loss)[:k]

    def summary(self) -> str:
        return (
            f"{self.unforced} unforced decisions, error rate {self.error_rate_memg:.2f} mEMG, "
            f"approx PR {self.approx_pr:.2f}"
        )


def score_decision(reference: Engine, pos, dice, chosen_result, ctx: CubeContext | None = None) -> Decision | None:
    from ..core.ids import position_id

    plays = legal_plays(pos, *dice)
    if len({p.result for p in plays}) <= 1:
        return None
    ranked = reference.rank_plays(pos, dice, ctx)
    best = ranked[0]
    chosen = next(m for m in ranked if m.play.result == chosen_result)
    return Decision(position_id(pos), tuple(dice), str(chosen.play), str(best.play), max(0.0, best.equity - chosen.equity))


def score_game(game: Game, reference: Engine, color=None) -> ErrorReport:
    """Replay a finished game and score every checker decision (of `color` if given)."""
    from ..core.match import MatchState

    report = ErrorReport()
    score, crawford, crawford_played = game.start
    replay = Game(match=MatchState(length=game.match.length, score=list(score), crawford_game=crawford,
                                   crawford_played=crawford_played, jacoby=game.match.jacoby,
                                   use_cube=game.match.use_cube))
    for a in game.actions:
        if a.kind is ActionKind.ROLL:
            if replay.turn is None:
                replay.begin(a.color, a.dice)
            else:
                replay.roll(*a.dice)
        elif a.kind is ActionKind.MOVE:
            if color is None or a.color is color:
                d = score_decision(
                    reference, replay.position(), replay.dice, a.play.result, cube_context(replay, a.color)
                )
                if d:
                    report.decisions.append(d)
            replay.play(a.play)
        elif a.kind is ActionKind.DOUBLE:
            replay.double()
        elif a.kind is ActionKind.TAKE:
            replay.take()
        elif a.kind is ActionKind.DROP:
            replay.drop()
    return report
