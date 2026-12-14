"""Backgammon rules: positions, legal plays, notation, IDs, match and cube state."""

from .moves import ALL_ROLLS, BAR_POINT, OFF, Play, SubMove, legal_plays, legal_results
from .notation import IllegalMoveError, format_play, parse_play
from .position import BAR, CHECKERS_PER_SIDE, NUM_POINTS, Color, GameResult, Position

__all__ = [
    "ALL_ROLLS",
    "BAR",
    "BAR_POINT",
    "CHECKERS_PER_SIDE",
    "NUM_POINTS",
    "OFF",
    "Color",
    "GameResult",
    "IllegalMoveError",
    "Play",
    "Position",
    "SubMove",
    "format_play",
    "legal_plays",
    "legal_results",
    "parse_play",
]
