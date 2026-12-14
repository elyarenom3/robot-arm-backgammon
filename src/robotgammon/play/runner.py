"""Run games and matches between two Players."""

from __future__ import annotations

from collections.abc import Callable

from ..core.game import Game
from ..core.match import MatchState
from ..core.position import Color
from ..records.log import MatchLog
from .players import DiceSource, Player

EventHook = Callable[[str, Game, dict], None]


def play_game(
    match: MatchState,
    white: Player,
    black: Player,
    dice: DiceSource,
    log: MatchLog | None = None,
    on_event: EventHook | None = None,
    max_turns: int = 1000,
) -> Game:
    game = Game(match=match)
    if log is not None:
        log.start_game(game)
    players = {Color.WHITE: white, Color.BLACK: black}

    def emit(event: str, **info) -> None:
        for p in players.values():
            p.notify(event, game, **info)
        if on_event:
            on_event(event, game, info)

    while True:
        w, b = dice.opening()
        if game.opening_roll(w, b):
            break
    emit("opening", dice=game.dice)

    for _ in range(max_turns):
        if game.is_over:
            break
        mover = players[game.turn]
        if game.dice is None:
            if (
                match.doubling_allowed()
                and game.cube.can_double(game.turn)
                and mover.should_double(game)
            ):
                game.double()
                emit("double", by=game.turn)
                responder = players[game.turn.other]
                if responder.should_take(game):
                    game.take()
                    emit("take", by=game.turn.other)
                else:
                    game.drop()
                    emit("drop", by=game.turn.other)
                    break
            game.roll(*dice.roll())
            emit("roll", dice=game.dice)
        plays = game.legal_plays()
        play = plays[0] if len(plays) == 1 else mover.choose_play(game)
        color = game.turn
        game.play(play)
        emit("move", color=color, play=play)
    emit("game_over", winner=game.winner, points=game.points)
    return game


def play_match(
    length: int,
    white: Player,
    black: Player,
    dice: DiceSource,
    log: MatchLog | None = None,
    on_event: EventHook | None = None,
    jacoby: bool = True,
    use_cube: bool = True,
    max_games: int = 1,
) -> MatchState:
    """A match to `length` points, or `max_games` money games when length is 0."""
    match = MatchState(length=length, jacoby=jacoby, use_cube=use_cube)
    games = 0
    while not match.is_over():
        play_game(match, white, black, dice, log, on_event)
        games += 1
        if match.is_money and games >= max_games:
            break
    return match
