"""One game of backgammon with absolute colors, a cube and a full action log.

This is the robot's source of truth for the game. Perception proposes what happened on
the physical board, the engine proposes what the robot should do, and every accepted
action lands here first. Logging (SGF, .mat) is generated from the action list.

White moves from its 24-point down to its 1-point and Black the other way; each side's
checkers are stored in its own numbering (see position.py).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from .match import Cube, MatchState
from .moves import Play, legal_plays
from .notation import parse_play
from .position import INITIAL_SIDE, Color, GameResult, Position, absolute_counts


class ActionKind(enum.Enum):
    ROLL = "roll"
    MOVE = "move"
    DOUBLE = "double"
    TAKE = "take"
    DROP = "drop"
    RESIGN = "resign"
    ACCEPT_RESIGN = "accept_resign"


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    color: Color
    dice: tuple[int, int] | None = None
    play: Play | None = None
    value: int = 0  # cube value after a take, or resignation level


class GameError(RuntimeError):
    pass


@dataclass
class Game:
    match: MatchState = field(default_factory=MatchState)
    cube: Cube = field(default_factory=Cube)
    white: tuple[int, ...] = INITIAL_SIDE
    black: tuple[int, ...] = INITIAL_SIDE
    turn: Color | None = None
    dice: tuple[int, int] | None = None
    actions: list[Action] = field(default_factory=list)
    winner: Color | None = None
    result: GameResult | None = None
    points: int = 0
    resign_offer: tuple[Color, GameResult] | None = None
    # The match as it stood when this game began: (score, crawford_game, crawford_played).
    # Finishing the game changes the match, and replaying it needs the old state.
    start: tuple = field(init=False, repr=False, default=())

    def __post_init__(self) -> None:
        m = self.match
        self.start = (tuple(m.score), m.crawford_game, m.crawford_played)

    # ------------------------------------------------------------------ views
    def position(self, color: Color | None = None) -> Position:
        """The position from `color`'s point of view (default: the player on turn)."""
        c = color if color is not None else self.turn
        if c is None:
            raise GameError("nobody is on turn yet")
        return Position(self.white, self.black) if c is Color.WHITE else Position(self.black, self.white)

    def absolute(self) -> list[int]:
        """24 signed counts, White's point numbering, White positive."""
        return absolute_counts(self.white, self.black)

    def bar(self, color: Color) -> int:
        return (self.white if color is Color.WHITE else self.black)[24]

    def off(self, color: Color) -> int:
        return 15 - sum(self.white if color is Color.WHITE else self.black)

    @property
    def is_over(self) -> bool:
        return self.winner is not None

    # ------------------------------------------------------------------ actions
    def opening_roll(self, white_die: int, black_die: int) -> bool:
        """Each side rolls one die. Returns False on a tie (roll again)."""
        if self.turn is not None:
            raise GameError("game already started")
        if white_die == black_die:
            return False
        self.turn = Color.WHITE if white_die > black_die else Color.BLACK
        d = (white_die, black_die) if self.turn is Color.WHITE else (black_die, white_die)
        self.dice = d
        self.actions.append(Action(ActionKind.ROLL, self.turn, dice=d))
        return True

    def begin(self, color: Color, dice: tuple[int, int]) -> None:
        """Start with a known first player and dice (replays, or the opening roll read
        off the table as a pair)."""
        if self.turn is not None:
            raise GameError("game already started")
        self.turn = color
        self.dice = dice
        self.actions.append(Action(ActionKind.ROLL, color, dice=dice))

    def roll(self, d1: int, d2: int) -> None:
        self._need_turn()
        if self.dice is not None:
            raise GameError("dice already rolled")
        if self.cube.offered_by is not None:
            raise GameError("a double is pending")
        self.dice = (d1, d2)
        self.actions.append(Action(ActionKind.ROLL, self.turn, dice=(d1, d2)))

    def legal_plays(self) -> list[Play]:
        self._need_turn()
        if self.dice is None:
            raise GameError("roll first")
        return legal_plays(self.position(), *self.dice)

    def play(self, play: Play | str) -> Play:
        self._need_turn()
        if self.dice is None:
            raise GameError("roll first")
        pos = self.position()
        if isinstance(play, str):
            play = parse_play(pos, *self.dice, play)
        elif play.result not in {p.result for p in legal_plays(pos, *self.dice)}:
            raise GameError("illegal play")
        self._set_from(self.turn, play.result)
        self.actions.append(Action(ActionKind.MOVE, self.turn, dice=self.dice, play=play))
        mover = self.turn
        if play.result.my_off == 15:
            self._finish(mover, play.result.result_for_winner(True), by_cube=False)
        else:
            self.turn = mover.other
            self.dice = None
        return play

    def double(self) -> None:
        self._need_turn()
        if self.dice is not None:
            raise GameError("you can only double before rolling")
        if not self.match.doubling_allowed():
            raise GameError("no doubling in the Crawford game")
        self.cube.offer(self.turn)
        self.actions.append(Action(ActionKind.DOUBLE, self.turn, value=self.cube.value * 2))

    def take(self) -> None:
        taker = self._pending_double_responder()
        self.cube.take()
        self.actions.append(Action(ActionKind.TAKE, taker, value=self.cube.value))

    def drop(self) -> None:
        taker = self._pending_double_responder()
        doubler = taker.other
        pts = self.cube.drop()
        self.actions.append(Action(ActionKind.DROP, taker))
        self.winner = doubler
        self.result = GameResult.SINGLE
        self.points = pts
        self.match.record_game(doubler, pts)

    def resign(self, color: Color, level: GameResult = GameResult.SINGLE) -> None:
        if self.is_over:
            raise GameError("game is over")
        self.resign_offer = (color, level)
        self.actions.append(Action(ActionKind.RESIGN, color, value=int(level)))

    def accept_resignation(self) -> None:
        if self.resign_offer is None:
            raise GameError("no resignation to accept")
        loser, level = self.resign_offer
        self.actions.append(Action(ActionKind.ACCEPT_RESIGN, loser.other, value=int(level)))
        self.resign_offer = None
        self._finish(loser.other, level, by_cube=False)

    def reject_resignation(self) -> None:
        self.resign_offer = None

    # ------------------------------------------------------------------ helpers
    def _need_turn(self) -> None:
        if self.is_over:
            raise GameError("game is over")
        if self.turn is None:
            raise GameError("opening roll first")

    def _pending_double_responder(self) -> Color:
        if self.cube.offered_by is None:
            raise GameError("no double pending")
        return self.cube.offered_by.other

    def _set_from(self, color: Color, pos: Position) -> None:
        if color is Color.WHITE:
            self.white, self.black = pos.me, pos.opp
        else:
            self.black, self.white = pos.me, pos.opp

    def _finish(self, winner: Color, result: GameResult, by_cube: bool) -> None:
        self.winner = winner
        self.result = result
        self.points = self.match.points_for(result, self.cube)
        self.match.record_game(winner, self.points)
        self.dice = None
