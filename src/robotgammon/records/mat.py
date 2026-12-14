"""Jellyfish .mat text export, the format XG, gnubg and BGBlitz all import.

Layout I copied from gnubg's own export:

     3 point match

     Game 1
     robot : 0                      human : 0
      1)                             31: 8/5 6/5
      2) 64: 24/18 13/9               Doubles => 2
      3)  Takes                      22: 13/11 13/11 6/4 6/4
          Wins 2 points

The left column (White here) starts at column 5 and the right column (Black) at
column 33. Points are each mover's own numbers with 25 for the bar and 0 for off,
and every checker step of a double is written out.
"""

from __future__ import annotations

from ..core.game import ActionKind
from ..core.moves import BAR_POINT
from ..core.position import Color
from .log import MatchLog

LEFT_COL = 5
RIGHT_COL = 33


def _move_text(dice: tuple[int, int], submoves) -> str:
    steps = " ".join(
        f"{25 if s.src == BAR_POINT else s.src}/{s.dst}{'*' if s.hit else ''}" for s in submoves
    )
    return f"{dice[0]}{dice[1]}: {steps}".rstrip() + " "


def write_mat(log: MatchLog) -> str:
    lines: list[str] = [f'; [EventDate "{log.date:%Y.%m.%d}"]', ""]
    lines.append(f" {log.length} point match" if log.length > 0 else " 0 point match")
    lines.append("")
    for n, entry in enumerate(log.games, start=1):
        g = entry.game
        lines.append(f" Game {n}")
        left = f" {log.white_name} : {entry.score_before[0]}"
        lines.append(left.ljust(32) + f"{log.black_name} : {entry.score_before[1]}")

        # Each row holds one White entry (left) and one Black entry (right).
        rows: list[list[str]] = []
        cur: list[str] = ["", ""]
        pending: dict[Color, tuple[int, int]] = {}

        def put(color: Color, text: str) -> None:
            nonlocal cur
            col = 0 if color is Color.WHITE else 1
            if cur[col] or (col == 0 and cur[1]):
                rows.append(cur)
                cur = ["", ""]
            cur[col] = text

        for a in g.actions:
            if a.kind is ActionKind.ROLL:
                pending[a.color] = a.dice
            elif a.kind is ActionKind.MOVE:
                put(a.color, _move_text(a.dice or pending.get(a.color, (0, 0)), a.play.submoves))
            elif a.kind is ActionKind.DOUBLE:
                put(a.color, f" Doubles => {a.value}")
            elif a.kind is ActionKind.TAKE:
                put(a.color, " Takes")
            elif a.kind is ActionKind.DROP:
                put(a.color, " Drops")
        if cur != ["", ""]:
            rows.append(cur)

        tail = ""
        if g.winner is not None:
            pts = g.points
            last_match = log.length > 0 and g.match.is_over() and entry is log.games[-1]
            tail = f"Wins {pts} {'point' if pts == 1 else 'points'}" + (" and the match" if last_match else "")
            # gnubg writes the win on the drop row when the winner's cell there is free.
            win_col = 0 if g.winner is Color.WHITE else 1
            ended_by_drop = bool(g.actions) and g.actions[-1].kind is ActionKind.DROP
            if ended_by_drop and rows and not rows[-1][win_col]:
                rows[-1][win_col] = " " + tail
                tail = ""

        for i, (l_txt, r_txt) in enumerate(rows, start=1):
            line = f"{i:>3}) " + l_txt
            if r_txt:
                line = line.ljust(RIGHT_COL) + r_txt
            lines.append(line)
        if tail:
            indent = LEFT_COL + 1 if g.winner is Color.WHITE else RIGHT_COL + 1
            lines.append(" " * indent + tail)
        lines.append("")
    return "\n".join(lines) + "\n"
