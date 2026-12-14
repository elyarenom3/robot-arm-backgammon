"""A match log: who played, the score before each game, and each game's actions."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

from ..core.game import Game
from ..core.position import Color


@dataclass
class GameEntry:
    game: Game
    score_before: tuple[int, int]  # (white, black)
    crawford: bool


@dataclass
class MatchLog:
    length: int
    white_name: str = "robot"
    black_name: str = "human"
    date: dt.date = field(default_factory=dt.date.today)
    jacoby: bool = True
    games: list[GameEntry] = field(default_factory=list)

    def start_game(self, game: Game) -> None:
        m = game.match
        self.games.append(
            GameEntry(game, (m.score[Color.WHITE], m.score[Color.BLACK]), m.crawford_game)
        )

    def save(self, directory: str | Path, stem: str | None = None) -> tuple[Path, Path]:
        from .mat import write_mat
        from .sgf import write_sgf

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        stem = stem or f"{self.date:%Y%m%d}-{self.white_name}-vs-{self.black_name}"
        sgf = d / f"{stem}.sgf"
        mat = d / f"{stem}.mat"
        sgf.write_text(write_sgf(self))
        mat.write_text(write_mat(self))
        return sgf, mat
