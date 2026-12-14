"""Readers for gnubg SGF and Jellyfish .mat, plus a replayer that rebuilds Game objects.

I use these to (a) check that my writers produce files gnubg agrees with, (b) replay
old robot games in the side screen, and (c) mine logged games for training positions.
Replaying goes through the legal move generator, so a corrupt file fails loudly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.game import Game
from ..core.match import MatchState
from ..core.moves import BAR_POINT, OFF, legal_plays
from ..core.notation import IllegalMoveError, apply_segments
from ..core.position import Color


@dataclass
class ParsedAction:
    color: Color
    kind: str  # "move", "double", "take", "drop"
    dice: tuple[int, int] | None = None
    steps: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class ParsedGame:
    length: int
    score_before: tuple[int, int]  # (white, black)
    white_name: str = ""
    black_name: str = ""
    crawford: bool = False
    winner: Color | None = None
    points: int = 0
    resigned: bool = False
    actions: list[ParsedAction] = field(default_factory=list)


# ---------------------------------------------------------------------- SGF
_PROP = re.compile(r"([A-Z]+)((?:\[(?:\\.|[^\]\\])*\])+)")
_VAL = re.compile(r"\[((?:\\.|[^\]\\])*)\]")


def _sgf_point(color: Color, ch: str) -> int:
    if ch == "y":
        return BAR_POINT
    if ch == "z":
        return OFF
    idx = ord(ch) - ord("a") if color is Color.WHITE else ord("x") - ord(ch)
    return idx + 1


def _split_trees(text: str) -> list[str]:
    trees, depth, start, esc, in_val = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_val:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "]":
                in_val = False
            continue
        if ch == "[":
            in_val = True
        elif ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                trees.append(text[start + 1 : i])
    return trees


def read_sgf(text: str) -> list[ParsedGame]:
    games: list[ParsedGame] = []
    for tree in _split_trees(text):
        # A node starts at a ';' that is followed by a property name.
        nodes = re.split(r";(?=[A-Z]+\[)", tree)
        props_list = []
        for node in nodes:
            props: dict[str, list[str]] = {}
            for m in _PROP.finditer(node):
                props.setdefault(m.group(1), []).extend(_VAL.findall(m.group(2)))
            if props:
                props_list.append(props)
        if not props_list:
            continue
        head = props_list[0]
        mi = {k: v for k, v in (x.split(":", 1) for x in head.get("MI", []) if ":" in x)}
        g = ParsedGame(
            length=int(mi.get("length", 0)),
            score_before=(int(mi.get("ws", 0)), int(mi.get("bs", 0))),
            white_name=head.get("PW", [""])[0],
            black_name=head.get("PB", [""])[0],
            crawford=any("CrawfordGame" in r for r in head.get("RU", [])),
        )
        if "RE" in head:
            m = re.match(r"([WB])\+(\d+)(R?)", head["RE"][0])
            if m:
                g.winner = Color.WHITE if m.group(1) == "W" else Color.BLACK
                g.points = int(m.group(2))
                g.resigned = bool(m.group(3))
        for props in props_list[1:]:
            for tag in ("W", "B"):
                if tag not in props:
                    continue
                color = Color.WHITE if tag == "W" else Color.BLACK
                val = props[tag][0]
                if val in ("double", "take", "drop"):
                    g.actions.append(ParsedAction(color, val))
                    continue
                dice = (int(val[0]), int(val[1]))
                letters = val[2:]
                steps = [
                    (_sgf_point(color, letters[i]), _sgf_point(color, letters[i + 1]))
                    for i in range(0, len(letters) - 1, 2)
                ]
                g.actions.append(ParsedAction(color, "move", dice, steps))
        games.append(g)
    return games


# ---------------------------------------------------------------------- .mat
_MAT_MOVE = re.compile(r"(\d)(\d):((?:\s*\d+/\d+\*?)*)")


def _mat_cell(cell: str, color: Color) -> ParsedAction | None:
    c = cell.strip()
    if not c:
        return None
    low = c.lower()
    if low.startswith("doubles"):
        return ParsedAction(color, "double")
    if low.startswith("takes"):
        return ParsedAction(color, "take")
    if low.startswith("drops") or low.startswith("passes"):
        return ParsedAction(color, "drop")
    if low.startswith("wins"):
        return None
    m = _MAT_MOVE.match(c)
    if not m:
        return None
    steps = []
    for tok in m.group(3).split():
        a, b = tok.rstrip("*").split("/")
        steps.append((int(a), int(b)))
    return ParsedAction(color, "move", (int(m.group(1)), int(m.group(2))), steps)


def read_mat(text: str, right_col: int = 33) -> list[ParsedGame]:
    length = 0
    m = re.search(r"(\d+)\s+point match", text)
    if m:
        length = int(m.group(1))
    games: list[ParsedGame] = []
    cur: ParsedGame | None = None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"\s*Game \d+", line):
            names = lines[i + 1]
            sm = re.findall(r"(\S.*?)\s*:\s*(\d+)", names)
            wn, ws = sm[0] if sm else ("", "0")
            bn, bs = sm[1] if len(sm) > 1 else ("", "0")
            cur = ParsedGame(length, (int(ws), int(bs)), wn.strip(), bn.strip())
            games.append(cur)
            i += 2
            continue
        rm = re.match(r"\s*\d+\)\s?(.*)$", line)
        if cur is not None and rm:
            body = line[line.index(")") + 1 :]
            # Column split: everything before right_col belongs to White.
            split = right_col - (line.index(")") + 1)
            left, right = body[:split], body[split:]
            for cell, color in ((left, Color.WHITE), (right, Color.BLACK)):
                act = _mat_cell(cell, color)
                if act:
                    cur.actions.append(act)
                wm = re.search(r"Wins (\d+) point", cell)
                if wm:
                    cur.winner, cur.points = color, int(wm.group(1))
        elif cur is not None and "Wins" in line:
            wm = re.search(r"Wins (\d+) point", line)
            col = len(line) - len(line.lstrip())
            cur.winner = Color.WHITE if col < right_col else Color.BLACK
            cur.points = int(wm.group(1)) if wm else 0
        i += 1
    return games


# ---------------------------------------------------------------------- replay
def replay(parsed: ParsedGame, match: MatchState | None = None) -> Game:
    """Rebuild a Game, checking every move against the rules."""
    m = match or MatchState(length=parsed.length)
    if match is None:
        m.score = [parsed.score_before[0], parsed.score_before[1]]
        m.crawford_game = parsed.crawford
    game = Game(match=m)
    for act in parsed.actions:
        if act.kind == "move":
            if game.turn is None:
                game.begin(act.color, act.dice)
            else:
                if game.turn is not act.color:
                    raise IllegalMoveError(f"{act.color.name} moved out of turn")
                game.roll(*act.dice)
            pos = game.position()
            target = apply_segments(pos, [(a, b, False) for a, b in act.steps])
            for p in legal_plays(pos, *act.dice):
                if p.result == target:
                    game.play(p)
                    break
            else:
                raise IllegalMoveError(f"illegal move {act.steps} with {act.dice}")
        elif act.kind == "double":
            if game.turn is None:
                game.turn = act.color
            game.double()
        elif act.kind == "take":
            game.take()
        elif act.kind == "drop":
            game.drop()
    return game
