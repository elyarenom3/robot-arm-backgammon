"""Match score, Crawford rule and the doubling cube.

Colors are absolute here (the robot can be either one). A match of length 0 is a money
session, where the Jacoby rule can apply and the score just accumulates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ids import GAME_PLAYING, MatchIdFields
from .position import Color, GameResult


@dataclass
class Cube:
    value: int = 1
    owner: Color | None = None  # None = centred
    offered_by: Color | None = None

    def can_double(self, color: Color) -> bool:
        if self.offered_by is not None:
            return False
        return self.owner is None or self.owner is color

    def offer(self, color: Color) -> None:
        if not self.can_double(color):
            raise ValueError(f"{color.name} cannot double now")
        self.offered_by = color

    def take(self) -> None:
        if self.offered_by is None:
            raise ValueError("no double to take")
        self.value *= 2
        self.owner = self.offered_by.other
        self.offered_by = None

    def drop(self) -> int:
        """Pass: the doubler wins the current cube value. Returns those points."""
        if self.offered_by is None:
            raise ValueError("no double to drop")
        pts = self.value
        self.offered_by = None
        return pts


@dataclass
class MatchState:
    length: int = 0  # 0 = money session
    score: list[int] = field(default_factory=lambda: [0, 0])  # indexed by Color
    crawford_game: bool = False  # the game being played now is the Crawford game
    crawford_played: bool = False
    jacoby: bool = True  # money only
    use_cube: bool = True
    games_played: int = 0

    @property
    def is_money(self) -> bool:
        return self.length == 0

    def away(self, color: Color) -> int:
        if self.is_money:
            return 0
        return self.length - self.score[color]

    def is_over(self) -> bool:
        return not self.is_money and max(self.score) >= self.length

    def winner(self) -> Color | None:
        if not self.is_over():
            return None
        return Color.WHITE if self.score[Color.WHITE] >= self.length else Color.BLACK

    def doubling_allowed(self) -> bool:
        return self.use_cube and not self.crawford_game

    def points_for(self, result: GameResult, cube: Cube) -> int:
        mult = int(result)
        if self.is_money and self.jacoby and cube.value == 1 and cube.owner is None:
            mult = 1  # Jacoby: gammons only count once the cube has been turned
        return mult * cube.value

    def record_game(self, winner: Color, points: int) -> None:
        """Add a finished game and move the Crawford state along."""
        was_crawford = self.crawford_game
        self.score[winner] += points
        self.games_played += 1
        if self.is_money:
            return
        if was_crawford:
            self.crawford_game = False
            self.crawford_played = True
        elif not self.crawford_played and not self.is_over():
            if self.away(Color.WHITE) == 1 or self.away(Color.BLACK) == 1:
                self.crawford_game = True

    def id_fields(
        self,
        cube: Cube,
        on_roll: Color,
        dice: tuple[int, int] = (0, 0),
        game_state: int = GAME_PLAYING,
        doubled: bool = False,
    ) -> MatchIdFields:
        """Fields for a gnubg Match ID. I checked by importing my .mat files: gnubg's
        player 0 is the left column, which is my White, so White -> 0 and Black -> 1."""

        def g(c: Color | None) -> int:
            return -1 if c is None else (0 if c is Color.WHITE else 1)

        turn = on_roll if cube.offered_by is None else cube.offered_by.other
        return MatchIdFields(
            cube=cube.value,
            cube_owner=g(cube.owner),
            player_on_roll=g(on_roll),
            crawford=self.crawford_game,
            game_state=game_state,
            turn=g(turn),
            doubled=doubled or cube.offered_by is not None,
            dice=dice,
            match_length=self.length,
            score=(self.score[Color.WHITE], self.score[Color.BLACK]),
            jacoby=self.jacoby,
        )
