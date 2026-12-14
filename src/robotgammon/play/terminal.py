"""Play against an engine in the terminal.

This is the first thing I built on top of the rules: the robot's brain with a keyboard
instead of an arm. Type moves like "24/18 13/11*" or "8/5(2)". Other commands:
    hint      show the engine's top moves for my position
    double    offer the cube (only before rolling)
    board     redraw the board
    resign    concede the game (single)
"""

from __future__ import annotations

from ..core.game import Game
from ..core.moves import Play
from ..core.notation import IllegalMoveError, parse_play
from ..core.position import Color, render_ascii
from ..engine.base import Engine
from .players import EnginePlayer, Player, cube_context


class TerminalPlayer(Player):
    def __init__(self, name: str = "you", hint_engine: Engine | None = None, input_fn=input, print_fn=print):
        self.name = name
        self.hint_engine = hint_engine
        self.input = input_fn
        self.print = print_fn
        self._wants_double = False

    def _board(self, game: Game) -> None:
        me = game.turn
        self.print(render_ascii(game.position(me), me_char="X", opp_char="O"))
        self.print(f"cube {game.cube.value} ({'centre' if game.cube.owner is None else game.cube.owner.name.lower()})"
                   f"  score {game.match.score[me]}-{game.match.score[me.other]}"
                   + (f" to {game.match.length}" if game.match.length else " (money)"))

    def should_double(self, game: Game) -> bool:
        self._board(game)
        ans = self.input("Roll or double? [r/d] ").strip().lower()
        return ans.startswith("d")

    def should_take(self, game: Game) -> bool:
        ans = self.input(f"{game.cube.offered_by.name.lower()} doubles to {game.cube.value * 2}. Take? [y/n] ")
        return ans.strip().lower().startswith("y")

    def choose_play(self, game: Game) -> Play:
        self._board(game)
        d1, d2 = game.dice
        while True:
            text = self.input(f"You rolled {d1}-{d2}. Your move: ").strip()
            if text == "board":
                self._board(game)
                continue
            if text == "hint" and self.hint_engine is not None:
                ranked = self.hint_engine.rank_plays(game.position(), game.dice, cube_context(game, game.turn))
                for i, m in enumerate(ranked[:5], start=1):
                    self.print(f"  {i}. {str(m.play):<24} {m.equity:+.3f}")
                continue
            try:
                return parse_play(game.position(), d1, d2, text)
            except IllegalMoveError as e:
                self.print(f"  {e}")


class LoudEnginePlayer(EnginePlayer):
    """An engine player that says what it is doing, for terminal games."""

    def __init__(self, engine: Engine, print_fn=print, **kw):
        super().__init__(engine, **kw)
        self.print = print_fn

    def notify(self, event: str, game: Game, **info) -> None:
        if event == "move" and info.get("color") is not None:
            who = "I" if self._is_me(game, info["color"]) else "You"
            self.print(f"{who} played {info['play']}")
            if who == "I" and self.last_ranking:
                top = self.last_ranking[0]
                if top.probs:
                    p = top.probs
                    self.print(f"  (win {p.win:.1%}, gammon {p.win_gammon:.1%}, lose gammon {p.lose_gammon:.1%})")
        elif event == "double":
            self.print(f"{info['by'].name.lower()} doubles")
        elif event in ("take", "drop"):
            self.print(f"{info['by'].name.lower()} {'takes' if event == 'take' else 'passes'}")
        elif event == "game_over":
            self.print(f"Game over: {info['winner'].name.lower()} wins {info['points']} point(s). "
                       f"Score {game.match.score[Color.WHITE]}-{game.match.score[Color.BLACK]}")

    def _is_me(self, game: Game, color: Color) -> bool:
        return getattr(self, "color", None) is color
