"""A game as plain data (dicts, lists, strings) and back.

Anything that has to carry a game across a process boundary uses this: the ROS
nodes, the side screen, saved sessions. Colours are written as "white"/"black".
The move history is not included (only how many moves have been made, which tells
one turn from the next); it is the position, the dice, the cube and the match that
another process needs to carry on from here.
"""

from __future__ import annotations

from .game import ActionKind, Game
from .match import Cube, MatchState
from .position import Color


def _c(color: Color | None) -> str | None:
    return None if color is None else color.name.lower()


def _color(name: str | None) -> Color | None:
    return None if name is None else Color[name.upper()]


def game_to_dict(game: Game, phase: str | None = None) -> dict:
    m = game.match
    return {
        "white": list(game.white),
        "black": list(game.black),
        "turn": _c(game.turn),
        "dice": None if game.dice is None else list(game.dice),
        "winner": _c(game.winner),
        "points": game.points,
        "moves": sum(1 for a in game.actions if a.kind is ActionKind.MOVE),
        "cube": {"value": game.cube.value, "owner": _c(game.cube.owner), "offered_by": _c(game.cube.offered_by)},
        "match": {"length": m.length, "score": [m.score[Color.WHITE], m.score[Color.BLACK]],
                  "crawford_game": m.crawford_game, "crawford_played": m.crawford_played,
                  "jacoby": m.jacoby, "use_cube": m.use_cube, "games_played": m.games_played},
        "phase": phase,
    }


def game_from_dict(d: dict) -> Game:
    m = d["match"]
    match = MatchState(length=int(m["length"]), score=[int(m["score"][0]), int(m["score"][1])],
                       crawford_game=bool(m["crawford_game"]), crawford_played=bool(m["crawford_played"]),
                       jacoby=bool(m["jacoby"]), use_cube=bool(m["use_cube"]), games_played=int(m["games_played"]))
    c = d["cube"]
    cube = Cube(int(c["value"]), _color(c["owner"]), _color(c["offered_by"]))
    return Game(match=match, cube=cube, white=tuple(int(v) for v in d["white"]),
                black=tuple(int(v) for v in d["black"]), turn=_color(d["turn"]),
                dice=None if d["dice"] is None else (int(d["dice"][0]), int(d["dice"][1])),
                winner=_color(d["winner"]), points=int(d.get("points", 0)))
