"""gnubg flavoured SGF (GM[6]).

What I worked out from files gnubg 1.1 writes itself:
  * one game tree per game, concatenated;
  * a move node is ";B[31qtst]": the dice, then from/to letter pairs, one pair per
    checker step (doubles get four pairs);
  * B's points are written as 'x' - index and W's as 'a' + index, where index is the
    mover's own 0-based point; the bar is 'y' and off is 'z';
  * cube actions are ";B[double]", ";W[take]", ";W[drop]";
  * RE[W+2] for a normal win, RE[W+2R] for a resignation;
  * RU[Crawford] in matches and RU[Crawford:CrawfordGame] in the Crawford game.
I map my White to SGF W and my Black to SGF B.
"""

from __future__ import annotations

from ..core.game import ActionKind
from ..core.moves import BAR_POINT, OFF
from ..core.position import Color
from .log import MatchLog


def _letter(color: Color, point: int) -> str:
    if point == BAR_POINT:
        return "y"
    if point == OFF:
        return "z"
    idx = point - 1
    return chr(ord("a") + idx) if color is Color.WHITE else chr(ord("x") - idx)


def _tag(color: Color) -> str:
    return "W" if color is Color.WHITE else "B"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("]", "\\]")


def write_sgf(log: MatchLog, app: str = "robotgammon:0.1.0") -> str:
    out: list[str] = []
    for n, entry in enumerate(log.games):
        g = entry.game
        rules = []
        if log.length > 0:
            rules.append("Crawford:CrawfordGame" if entry.crawford else "Crawford")
        elif log.jacoby:
            rules.append("Jacoby")
        head = (
            f"(;FF[4]GM[6]CA[UTF-8]AP[{app}]"
            f"MI[length:{log.length}][game:{n}][ws:{entry.score_before[0]}][bs:{entry.score_before[1]}]"
            f"PW[{_escape(log.white_name)}]PB[{_escape(log.black_name)}]DT[{log.date:%Y-%m-%d}]"
        )
        if rules:
            head += f"RU[{':'.join(rules) if len(rules) > 1 else rules[0]}]"
        if g.winner is not None:
            resigned = any(a.kind is ActionKind.ACCEPT_RESIGN for a in g.actions)
            head += f"RE[{_tag(g.winner)}+{g.points}{'R' if resigned else ''}]"
        nodes = [head]
        pending_roll: tuple[Color, tuple[int, int]] | None = None
        for a in g.actions:
            if a.kind is ActionKind.ROLL:
                pending_roll = (a.color, a.dice)
            elif a.kind is ActionKind.MOVE:
                d = a.dice or (pending_roll[1] if pending_roll else (0, 0))
                steps = "".join(_letter(a.color, s.src) + _letter(a.color, s.dst) for s in a.play.submoves)
                nodes.append(f";{_tag(a.color)}[{d[0]}{d[1]}{steps}]")
                pending_roll = None
            elif a.kind is ActionKind.DOUBLE:
                nodes.append(f";{_tag(a.color)}[double]")
            elif a.kind is ActionKind.TAKE:
                nodes.append(f";{_tag(a.color)}[take]")
            elif a.kind is ActionKind.DROP:
                nodes.append(f";{_tag(a.color)}[drop]")
            # Resignations only show up in RE[...+R]; I have not seen gnubg write a node for them.
        out.append("\n".join(nodes) + ")\n")
    return "".join(out)
