"""Game records: a match log plus exporters to gnubg SGF and Jellyfish .mat.

I save every game the robot plays in both formats so gnubg (SGF) or XG (.mat) can
analyse the human's play afterwards and produce a PR for the post-game report.
"""

from .log import GameEntry, MatchLog
from .mat import write_mat
from .sgf import write_sgf

__all__ = ["GameEntry", "MatchLog", "write_mat", "write_sgf"]
