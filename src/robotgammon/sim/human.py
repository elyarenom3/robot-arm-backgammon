"""A simulated opponent sitting across the table.

It plays like a person at a real board: it waits for its turn, sometimes doubles,
rolls the dice down the tower, then moves its checkers one at a time with a hand over
the board while it does. It sometimes pauses between checkers with the hand out of
view, so the robot sees half-finished moves and has to wait them out. It is driven by
the camera: every frame the game manager captures lets it take one small step, which
is roughly what happens in real time.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.game import ActionKind, Game
from ..core.notation import format_play
from ..core.position import Color
from ..manager.fsm import Phase
from ..manager.interaction import HumanEvent, Interaction
from ..manip.planner import plan_play
from ..play.players import EnginePlayer
from ..rig.geometry import BoardGeometry
from .world import SimWorld


def hand_polygon(geom: BoardGeometry, xy) -> np.ndarray:
    """A hand and forearm reaching in from the human's side of the table to `xy`."""
    x, y = float(xy[0]), float(xy[1])
    far = geom.depth + 90.0
    return np.array([[x - 38.0, y - 40.0], [x + 38.0, y - 40.0], [x + 45.0, y + 20.0],
                     [x + 40.0, far], [x - 40.0, far], [x - 45.0, y + 20.0]])


class SimHuman:
    def __init__(self, world: SimWorld, geom: BoardGeometry, player: EnginePlayer, color: Color,
                 interaction: Interaction, seed: int = 0, pause_prob: float = 0.3,
                 slow: int = 1):
        self.world = world
        self.geom = geom
        self.player = player
        self.color = color
        self.io = interaction
        self.rng = np.random.default_rng(seed)
        self.pause_prob = pause_prob
        self.slow = max(1, slow)  # frames per hand stage
        self.manager = None
        self._turn = None
        self._doubled_considered = False
        self._rolled = False
        self._reroll = False
        self._queue: list = []
        self._stage = 0
        self._tick = 0
        self._move_key = None
        self.last_play = ""
        self._expected: tuple | None = None
        self._setup = False
        self.stats = {"rolls": 0, "rerolls": 0, "doubles": 0, "transfers": 0, "pauses": 0, "fixes": 0}

    # ------------------------------------------------------------------ hooks
    def attach(self, manager) -> None:
        self.manager = manager
        manager.listeners.append(self.on_event)

    def on_event(self, event: str, payload: dict) -> None:
        if event == "say" and "cocked" in payload.get("text", "") and self._is_my_roll():
            self._reroll = True
        if event == "help":
            self._expected = payload.get("expected")
            if "dice flat" in payload.get("text", ""):
                for d in self.world.dice:
                    d.cocked, d.tilt = False, 0.0
        if event == "say" and "set the board up" in payload.get("text", ""):
            self._setup = True

    def answer(self, question: str, options: Sequence[str]) -> str | None:
        """Questions the robot asks out loud."""
        g = self.manager.game if self.manager else None
        q = question.lower()
        if "take or drop" in q and g is not None:
            take = self.player.should_take(g)
            if take:
                # I turn the cube to its new value; it is already on my side.
                self.world.cube.value = g.cube.value * 2
            return "take" if take else "drop"
        if "which move" in q:
            return self.last_play if self.last_play in options else options[-1]
        if "dice" in q and "say" in q:
            v = sorted(d.value for d in self.world.dice)
            return f"{v[0]}{v[1]}"
        if "cube" in q and "done" in options:
            self.world.cube.pos = np.array([*self.geom.cube_pose("human").xy(), 0.0])
            return "done"
        if "tower" in q:
            self.world.human_roll()
            return "done"
        if "done" in options:
            self.fix_board()
            return "done"
        return options[0] if options else None

    def fix_board(self) -> None:
        """The robot asked for a hand: put every checker where the game says it is (if
        it said), and get my hands out of the way."""
        self.world.hands = []
        if self._expected is None:
            return
        w, b = self._expected
        self.world.set_position(w, b, sloppiness=self.world.human_sloppiness * 0.5)
        self.stats["fixes"] += 1

    # ------------------------------------------------------------------ one frame
    def _turn_key(self, g: Game):
        # Following the game from another process (the ROS simulator), I see a fresh
        # copy of it every few frames, so the copy's identity means nothing; the mirror
        # then tells me which turn it is.
        key = getattr(self.manager, "turn_key", None)
        if key is not None:
            return key
        return id(g), sum(1 for a in g.actions if a.kind is ActionKind.MOVE)

    def _is_my_roll(self) -> bool:
        m = self.manager
        return m is not None and m.game is not None and m.game.turn is self.color and m.phase is Phase.HUMAN_CUBE_OR_ROLL

    def step(self) -> None:
        m = self.manager
        if self._setup:
            # Between games I put every checker back on its starting point.
            from ..core.position import INITIAL_SIDE

            self._setup = False
            self.world.set_position(INITIAL_SIDE, INITIAL_SIDE, sloppiness=self.world.human_sloppiness * 0.5)
            self.world.cube.value = 1
            self.world.cube.pos = np.array([*self.geom.cube_pose("centre").xy(), 0.0])
            self.world.hands = []
            return
        if m is None or m.game is None or m.game.is_over or m.game.turn is not self.color:
            return
        g = m.game
        self._tick += 1
        if m.phase is Phase.HUMAN_CUBE_OR_ROLL and g.dice is None:
            self._cube_or_roll(g)
        elif m.phase is Phase.HUMAN_MOVE and g.dice is not None:
            if self._tick % self.slow == 0:
                self._move(g)

    def _cube_or_roll(self, g: Game) -> None:
        key = self._turn_key(g)
        if key != self._turn:
            self._turn = key
            self._doubled_considered = False
            self._rolled = False
            self._reroll = False
        if not self._doubled_considered:
            self._doubled_considered = True
            if (g.match.doubling_allowed() and g.cube.can_double(self.color) and g.cube.offered_by is None
                    and self.player.should_double(g)):
                # Turn the cube up and slide it over to the robot's side.
                self.world.cube.value = g.cube.value * 2
                self.world.cube.pos = np.array([*self.geom.cube_pose("robot").xy(), 0.0])
                self.io.push(HumanEvent("double"))
                self.stats["doubles"] += 1
                return
        if not self._rolled or self._reroll:
            self.world.human_roll()
            self.stats["rerolls" if self._rolled else "rolls"] += 1
            self._rolled, self._reroll = True, False

    def _move(self, g: Game) -> None:
        key = self._turn_key(g)
        if key != self._move_key:
            self._move_key = key
            play = self.player.choose_play(g)
            self.last_play = format_play(play.submoves)
            self._queue = plan_play(g.white, g.black, self.color, play, self.geom)
            self._stage = 0
        if not self._queue:
            self.world.hands = []
            return
        t = self._queue[0]
        if self._stage == 0:
            self.world.hands = [hand_polygon(self.geom, self.geom.pose(t.src).xy())]
            self._stage = 1
        elif self._stage == 1:
            self.world.human_transfer(t.color, t.src, t.dst)
            self.world.hands = [hand_polygon(self.geom, self.geom.pose(t.dst).xy())]
            self.stats["transfers"] += 1
            self._stage = 2
        else:
            self._queue.pop(0)
            if not self._queue or self.rng.random() < self.pause_prob:
                self.world.hands = []
                if self._queue:
                    self.stats["pauses"] += 1
            self._stage = 0
