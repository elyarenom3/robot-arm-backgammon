"""The game manager: one physical game of backgammon, start to finish.

It is written as plain sequential code rather than a table of states, because a game
really is sequential: set up, opening roll, then turns until someone wins. The waits
inside it (for dice to settle, for the human to finish moving) poll the camera, so on
the real rig and in the simulator the same code runs; in the simulator every frame I
capture also lets the simulated human take one step.

How each side's turn works physically:

Robot's turn
  1. cube: the engine decides; if I double, I slide the cube to the human and ask;
  2. roll: I pick both dice out of the tray and drop them down the tower, look whether
     either stayed behind, then read them (cocked or unreadable means roll again);
  3. move: the engine picks the play, the planner turns it into transfers, and I pick
     each checker where the camera saw it at the start of the turn. The cup can't feel
     whether it has one, so after each transfer I check that its spot is empty;
  4. check: I park out of the way, look once, and fix anything placed badly.

Human's turn
  1. they either double (button or voice) or roll the dice down the tower;
  2. I read the dice when they have settled;
  3. I watch: while hands are over the board nothing counts; when the table is still I
     ask the estimator which legal move this is. Two still frames agreeing with high
     confidence and the move is accepted. If it looks like a partial move I keep
     waiting; if nothing legal fits I say so; if I am unsure I ask.
"""

from __future__ import annotations

import enum
import json
import math
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from ..core.game import Game
from ..core.match import MatchState
from ..core.moves import Play
from ..core.notation import format_play
from ..core.position import INITIAL_SIDE, Color, Position
from ..engine.base import Engine
from ..manip.confirm import PickConfirmer, seen_at
from ..manip.executor import Executor, clear_of
from ..manip.planner import plan_play
from ..manip.primitives import ManipulationError
from ..play.players import EnginePlayer, cube_context
from ..records.log import MatchLog
from ..rig.geometry import Place, Slot
from .interaction import Interaction
from .table import Table

Listener = Callable[[str, dict], None]


class Phase(enum.Enum):
    SETUP = "setup"
    OPENING = "opening"
    ROBOT_CUBE = "robot_cube"
    ROBOT_ROLL = "robot_roll"
    ROBOT_MOVE = "robot_move"
    HUMAN_CUBE_OR_ROLL = "human_cube_or_roll"
    HUMAN_MOVE = "human_move"
    WAIT_HELP = "wait_help"
    GAME_OVER = "game_over"


class NeedHelp(RuntimeError):
    pass


@dataclass
class ManagerConfig:
    robot_color: Color = Color.WHITE
    accept_confidence: float = 0.97
    stable_frames: int = 2
    max_frames: int = 600  # per wait
    dice_retries: int = 3
    illegal_margin: float = 8.0  # log-likelihood gap that means "no legal move fits"
    fit_margin: float = 6.0  # a move must explain the image this close to the best free fit
    ask_after_static: int = 12  # still frames without a confident move before asking
    prior_temperature: float = 0.15
    place_tol: float = 3.0
    die_moved: float = 8.0  # a die closer than this to where it was hasn't been thrown
    frame_interval: float = 0.0  # seconds between polls on the real rig


@dataclass
class TurnStats:
    color: str
    dice: tuple[int, int] | None = None
    play: str = ""
    seconds: float = 0.0
    frames: int = 0
    confidence: float = float("nan")
    transfers: int = 0
    corrections: int = 0
    rerolls: int = 0
    notes: list[str] = field(default_factory=list)
    game: int = 0  # which game of the session, from 1
    # One entry per checker transfer on my turns:
    picks: list[int] = field(default_factory=list)  # tries it took to pick it up (0: never did)
    place_errors: list[float | None] = field(default_factory=list)  # mm off its target, seen with the arm parked
    transfer_seconds: list[float] = field(default_factory=list)
    helps: int = 0  # times a person had to step in during this turn
    # Where a turn of mine went, in seconds: cube, roll (the arm), read (the dice),
    # think, look, move (every transfer), check (the arm parked, the board looked over).
    phases: dict[str, float] = field(default_factory=dict)


@contextmanager
def _timed(clock: Callable[[], float], stats: TurnStats, phase: str):
    t0 = clock()
    try:
        yield
    finally:
        stats.phases[phase] = round(stats.phases.get(phase, 0.0) + clock() - t0, 3)


class GameManager:
    def __init__(self, table: Table, perception, robot: EnginePlayer, interaction: Interaction,
                 config: ManagerConfig | None = None, prior_engine: Engine | None = None,
                 listeners: list[Listener] | None = None, log: MatchLog | None = None):
        self.table = table
        self.per = perception
        self.robot = robot
        self.io = interaction
        self.cfg = config or ManagerConfig()
        self.prior_engine = prior_engine
        self.listeners = listeners or []
        self.log = log
        self.geom = table.geom
        self.robot_color = self.cfg.robot_color
        self.human_color = self.robot_color.other
        self.phase = Phase.SETUP
        self.dice_xy: list = []
        self.cube_where = "centre"
        self.turns: list[TurnStats] = []
        self.game: Game | None = None
        self.games_started = 0
        self.games_finished = 0
        # What turns are timed with. The simulator adds the simulated arm's own clock,
        # so a turn there takes as long as the real arm would plus all the computing.
        self.clock: Callable[[], float] = time.time
        self.started = self.clock()
        # Every throw of the dice that settled (cocked ones too), and every time a
        # person had to step in. Both go into the session record for the metrics.
        self.throws: list[dict] = []
        self.interventions: list[dict] = []
        self._last_img = None
        ctl = getattr(getattr(table, "manip", None), "ctl", None)
        if ctl is not None and hasattr(ctl, "on_blocked"):
            ctl.on_blocked = self._arm_blocked

    # ------------------------------------------------------------------ plumbing
    def emit(self, event: str, **payload) -> None:
        payload.setdefault("phase", self.phase.value)
        payload.setdefault("robot", self.robot_color.name.lower())
        if self.game is not None:
            payload.setdefault("board", {"white": list(self.game.white), "black": list(self.game.black)})
            payload.setdefault("score", {c.name.lower(): self.game.match.score[c] for c in Color})
            payload.setdefault("cube", {"value": self.game.cube.value,
                                        "owner": None if self.game.cube.owner is None else self.game.cube.owner.name.lower()})
        for fn in self.listeners:
            try:
                fn(event, payload)
            except Exception as e:  # a broken listener must not stop the game
                print(f"listener error on {event}: {e}")

    def say(self, text: str, **meta) -> None:
        self.io.say(text, **meta)
        self.emit("say", text=text)

    def _frame(self):
        while getattr(self.io, "paused", False):
            time.sleep(0.2)
        if self.cfg.frame_interval:
            self.table.wait(self.cfg.frame_interval)
        img = self.table.capture()
        self._last_img = img
        return img

    def _sides(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.game.white, self.game.black

    # ------------------------------------------------------------------ match / game
    def play_match(self, length: int, jacoby: bool = True, use_cube: bool = True, max_games: int = 1) -> MatchState:
        match = MatchState(length=length, jacoby=jacoby, use_cube=use_cube)
        games = 0
        self.say("Let's play." if length == 0 else f"Let's play a {length}-point match.")
        while not match.is_over():
            self.play_game(match)
            games += 1
            if match.is_money and games >= max_games:
                break
        self.emit("match_over", winner=None if match.winner() is None else match.winner().name.lower())
        return match

    def play_game(self, match: MatchState) -> Game:
        self.game = Game(match=match)
        self.games_started += 1
        if self.log is not None:
            self.log.start_game(self.game)
        self.setup()
        self.opening()
        while not self.game.is_over:
            if self.game.turn is self.robot_color:
                self.robot_turn()
            else:
                self.human_turn()
        self.phase = Phase.GAME_OVER
        self.games_finished += 1
        g = self.game
        who = "I" if g.winner is self.robot_color else "You"
        kind = {1: "", 2: " a gammon", 3: " a backgammon"}[int(g.result)]
        self.say(f"{who} win{kind}, {g.points} point{'s' if g.points != 1 else ''}.")
        self.emit("game_over", winner=g.winner.name.lower(), points=g.points, result=int(g.result))
        return g

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        """Make sure the board starts in the opening position."""
        self.phase = Phase.SETUP
        self.emit("setup")
        for attempt in range(self.cfg.max_frames):
            img = self._frame()
            view = self.per.board(img)
            w, b, _ = self.per.estimator.resync(view.observation, hint=(INITIAL_SIDE, INITIAL_SIDE))
            if (w, b) == (INITIAL_SIDE, INITIAL_SIDE):
                self.cube_where = "centre"
                return
            if attempt == 0:
                self.say("Could you set the board up for a new game? Tell me when it's ready.")
            ev = self.io.poll()
            if ev is not None and ev.kind == "done":
                continue
        raise NeedHelp("the board never reached the starting position")

    # ------------------------------------------------------------------ dice
    def read_dice(self, roller: str) -> tuple[int, int]:
        """Read two dice once they have settled. Returns them in tray order (left to
        right as the camera sees them). Cocked dice mean a reroll by whoever rolled."""
        for _ in range(self.cfg.dice_retries * 3):
            img = self._frame()
            r1 = self.per.dice(img)
            img = self._frame()
            r2 = self.per.dice(img)
            if r1.ok and r2.ok and r1.values == r2.values:
                self.dice_xy = [d.xy for d in r2.dice]
                self.throws.append({"by": roller, "dice": [int(v) for v in r2.values[:2]], "cocked": False})
                return r2.values[0], r2.values[1]
            if r2.any_cocked:
                self.dice_xy = [d.xy for d in r2.dice]
                self.throws.append({"by": roller, "dice": None, "cocked": True})
                raise _Cocked()
        d = self._ask_dice()
        self.throws.append({"by": roller, "dice": list(d), "cocked": False, "asked": True})
        return d

    def _ask_dice(self) -> tuple[int, int]:
        self._intervened("dice", "I can't read the dice.")
        ans = self.io.ask("I can't read the dice. What do they say?", [f"{a}{b}" for a in range(1, 7) for b in range(a, 7)])
        if ans is None:
            raise NeedHelp("dice unreadable")
        return int(ans[0]), int(ans[1])

    def locate_dice(self) -> list:
        """Where the dice are now, readable or not (so I can pick them up)."""
        r = self.per.dice(self._frame())
        self.dice_xy = [d.xy for d in r.dice]
        return self.dice_xy

    def robot_roll(self, stats: TurnStats | None = None) -> tuple[int, int]:
        stats = stats or TurnStats("robot")  # the opening's rolls aren't anyone's turn
        for _attempt in range(self.cfg.dice_retries):
            if len(self.dice_xy) != 2:
                self.locate_dice()
            if len(self.dice_xy) != 2:
                self.ask_for_help("I can only see one die. Could you put both in the tray and press done?")
                self.locate_dice()
                continue
            self.emit("robot_rolling")
            with _timed(self.clock, stats, "roll"):
                thrown = self._throw(list(self.dice_xy))
            if not thrown:
                self.ask_for_help("I couldn't get hold of a die. Could you drop both down the tower for me and press done?")
            elif not self._both_in_tray():
                self.ask_for_help("I've lost a die somewhere. Could you put both in the tray and press done?")
                self.dice_xy = []
                continue  # neither of us rolled those, so I roll again
            try:
                with _timed(self.clock, stats, "read"):
                    return self.read_dice("robot")
            except _Cocked:
                self.say("One of them is cocked. Rolling again.")
                if self.turns:
                    self.turns[-1].rerolls += 1
        # Still cocked after several rolls: the tray keeps tipping them, or I keep
        # misjudging a flat die. Either way a person sorts it out in a second.
        self.ask_for_help("I keep seeing a cocked die. Could you lay both dice flat in the tray and press done?")
        try:
            return self.read_dice("robot")
        except _Cocked:
            return self._ask_dice()

    def _throw(self, dice_xy: list, tries: int = 3) -> bool:
        """Both dice down the tower. True once neither is where it was.

        I may not have felt a die staying behind, and reading last turn's number off it
        would be cheating, so I look. A die that's still (nearly) where it lay wasn't
        thrown, whatever it shows, and only that one goes again."""
        todo = list(dice_xy)
        for _ in range(tries):
            n = self.table.robot_roll(todo)
            # Out of the camera's way before I look: the arm finishes over the tray,
            # right where the dice land. Left there, it hid them from me, and when I
            # had no move it hid your next roll too, since nothing else moved it.
            self.table.park()
            now = [d.xy for d in self.per.dice(self._frame()).dice]
            left = [p for p in now if any(math.dist(p, q) < self.cfg.die_moved for q in todo)]
            if not left:
                return n >= len(todo)
            todo = left
        return False

    def _both_in_tray(self, looks: int = 4) -> bool:
        return any(len(self.per.dice(self._frame()).dice) >= 2 for _ in range(looks))

    # ------------------------------------------------------------------ opening
    def opening(self) -> None:
        self.phase = Phase.OPENING
        self.say("Opening roll. I'll roll both: the die nearer me is mine.")
        while True:
            d = self.robot_roll()
            xy = list(self.dice_xy)
            if len(xy) == 2:
                mine_first = xy[0][1] <= xy[1][1]
            else:
                mine_first = True
            robot_die, human_die = (d[0], d[1]) if mine_first else (d[1], d[0])
            w, b = (robot_die, human_die) if self.robot_color is Color.WHITE else (human_die, robot_die)
            if self.game.opening_roll(w, b):
                break
            self.say(f"Both {robot_die}s. Again.")
        first = "I" if self.game.turn is self.robot_color else "You"
        self.say(f"I rolled {robot_die}, you rolled {human_die}. {first} go first with {self.game.dice[0]}-{self.game.dice[1]}.")
        self.emit("opening", dice=list(self.game.dice), first=self.game.turn.name.lower())

    # ------------------------------------------------------------------ robot's turn
    def robot_turn(self) -> None:
        g = self.game
        stats = TurnStats("robot", game=self.games_started)
        self.turns.append(stats)
        t0 = self.clock()
        if g.dice is None:
            self.phase = Phase.ROBOT_CUBE
            with _timed(self.clock, stats, "cube"):
                doubled = g.match.doubling_allowed() and g.cube.can_double(self.robot_color) \
                    and self.robot.should_double(g)
                if doubled and self.robot_double():
                    stats.seconds = self.clock() - t0
                    return
            self.phase = Phase.ROBOT_ROLL
            d = self.robot_roll(stats)
            g.roll(*d)
            self.emit("roll", by="robot", dice=list(d))
        stats.dice = tuple(g.dice)
        plays = g.legal_plays()
        if len(plays) == 1 and not plays[0].submoves:
            self.say(f"{g.dice[0]}-{g.dice[1]}. I can't move.")
            g.play(plays[0])
            self.emit("move", by="robot", play="", text="no move")
            return
        with _timed(self.clock, stats, "think"):
            play = plays[0] if len(plays) == 1 else self.robot.choose_play(g)
        text = format_play(play.submoves)
        stats.play = text
        self.say(f"{g.dice[0]}-{g.dice[1]}. I play {text}.", play=text)
        self.phase = Phase.ROBOT_MOVE
        before_w, before_b = self._sides()
        transfers = plan_play(before_w, before_b, self.robot_color, play, self.geom)
        stats.transfers = len(transfers)
        with _timed(self.clock, stats, "look"):
            start_view = self.per.board(self._frame())
        # Reference for spotting hands while I move: the table as it is right now, and
        # the spots I'm about to change myself, which don't count.
        if self._last_img is not None:
            self.per.hands.set_background(self._last_img)
        self.per.hands.expected = [self.geom.pose(s).xy() for t in transfers for s in (t.src, t.dst)]
        self.emit("robot_moving", play=text, transfers=len(transfers))
        executor = Executor(self.table.manip, lambda slot, color: self.per.locate(slot, color, start_view),
                            place_tol=self.cfg.place_tol, verify_every=False,
                            place_adjust=self._placement_adjuster(start_view), clock=self.clock,
                            confirm=PickConfirmer(self.geom, lambda: self.per.board(self._frame()),
                                                  self.table.park, self.per.hidden))
        results = []
        try:
            try:
                with _timed(self.clock, stats, "move"):
                    results = self.table.execute(transfers, executor)
            except ManipulationError as e:
                res_w, res_b = _after(before_w, before_b, self.robot_color, play)
                self.ask_for_help(f"I fumbled that ({e}). Could you finish {text} for me and press done?",
                                  expected=(res_w, res_b))
            finally:
                done = getattr(executor, "results", None) or results or []
                stats.picks = [r.attempts if r.target_xy is not None else 0 for r in done]
                stats.transfer_seconds = [round(r.seconds, 3) for r in done]
            g.play(play)
            targets = {id(r.transfer): r.target_xy for r in results or [] if r.target_xy is not None}
            with _timed(self.clock, stats, "check"):
                stats.corrections += self.verify_robot_move(transfers, targets, stats)
        finally:
            self.per.hands.expected = []
        self.dice_xy = []  # the dice haven't moved, but look again before the next roll
        stats.seconds = self.clock() - t0
        self.emit("move", by="robot", play=text, dice=list(stats.dice), before=[list(before_w), list(before_b)],
                  ranking=self._ranking_payload())

    def _ranking_payload(self) -> list:
        out = []
        for m in (self.robot.last_ranking or [])[:5]:
            out.append({"play": format_play(m.play.submoves), "equity": round(float(m.equity), 3),
                        "win": round(float(m.probs.win), 3) if m.probs is not None else None})
        return out

    def _placement_adjuster(self, view):
        """Placement targets nudged clear of the checkers I can see, so a neighbour a
        person left a few mm off its slot doesn't make me land on its rim. On the bar,
        where people leave checkers anywhere, I take another slot if mine isn't free."""
        seen = [np.array([d.x, d.y], float) for d in getattr(view, "detections", [])]
        placed: list = []
        geom = self.geom

        def adjust(t, xy, picked):
            if picked is not None and seen:
                # The checker I'm holding is no longer an obstacle where it was.
                i = int(np.argmin([np.linalg.norm(o - picked) for o in seen]))
                if np.linalg.norm(seen[i] - picked) < geom.cd * 0.5:
                    seen.pop(i)
            out = np.asarray(xy, float)
            if geom.pose(t.dst).z < geom.ct + 0.5:  # not going on top of another one
                if t.dst.place is Place.POINT:
                    out = clear_of(out, seen + placed, geom.cd)
                elif t.dst.place is Place.BAR:
                    out = self._free_on_the_bar(t.dst, seen + placed)
            placed.append(out)
            return out

        return adjust

    def _free_on_the_bar(self, dst: Slot, there: list) -> np.ndarray:
        geom, n = self.geom, int(self.geom.fixtures["bar_slots"])
        slots = [geom.pose(Slot(Place.BAR, int(c), k, c)).xy() for c in (dst.color, dst.color.other) for k in range(n)]
        first = geom.pose(dst).xy()
        for xy in [first, *slots]:
            if all(np.linalg.norm(xy - o) > geom.cd + 1.0 for o in there):
                return xy
        return first

    def verify_robot_move(self, transfers, targets: dict | None = None, stats: TurnStats | None = None) -> int:
        """Look at the board with the arm out of the way; re-place anything that is off
        its slot. Returns how many corrections I made. The first look is also my
        placement error for the metrics (None where I couldn't find the checker)."""
        self.table.park()
        targets = targets or {}
        corrections = 0
        for _round in range(2):
            view = self.per.board(self._frame())
            bad = []
            for t in transfers:
                target = targets.get(id(t), self.geom.pose(t.dst).xy())
                seen = self.per.locate(t.dst, t.color, view, near=target)
                err = None if seen is None else float(np.linalg.norm(seen[:2] - target))
                if _round == 0 and stats is not None:
                    stats.place_errors.append(None if err is None else round(err, 2))
                if err is None or err > self.cfg.place_tol:
                    bad.append((t, seen, target))
            if not bad:
                break
            for t, seen, target in bad:
                pose = self.geom.pose(t.dst)
                if seen is None:
                    # Not where I put it. Perhaps I never picked it up in the first place.
                    seen = self._left_behind(t, view)
                    if seen is None:
                        continue
                if self.table.manip.pick(seen[:2], float(seen[2])) is not False:
                    self.table.manip.place(target, pose.z)
                    corrections += 1
            self.table.park()
        # Last word: does the whole board look like what the game record says?
        w, b = self._sides()
        view = self.per.board(self._frame())
        rw, rb, _ = self.per.estimator.resync(view.observation, hint=(w, b))
        if (rw, rb) != (w, b):
            self.ask_for_help("Something on the board doesn't look like I left it. Could you check my last move and press done?",
                              expected=(w, b))
        return corrections

    def _left_behind(self, t, view) -> np.ndarray | None:
        """Where the top of the checker for this transfer still is, if it never left."""
        src = self.geom.pose(t.src)
        if t.src.place is Place.BAR:
            # It can be anywhere on the bar, but there's one more there than there should be.
            there = [np.array([d.x, d.y, self.geom.ct]) for d in getattr(view, "detections", [])
                     if d.color is t.color and self.geom.locate(d.x, d.y)[0] == "bar"]
            return there[0] if len(there) > self._sides()[int(t.color)][24] else None
        if src.z > self.geom.ct + 0.5:
            return None  # one under it would look the same
        return self.per.locate(t.src, t.color, view) if seen_at(view, src.xy(), t.color, 0.4 * self.geom.cd) else None

    def robot_double(self) -> bool:
        """Offer the cube. Returns True if the game ended (the human dropped)."""
        g = self.game
        g.double()
        value = g.cube.value * 2
        self.emit("double", by="robot", value=value)
        self._slide_cube("human")
        ans = self.io.ask(f"I double to {value}. Take or drop?", ["take", "drop"])
        if ans == "take":
            g.take()
            self.say(f"Good, the cube's yours at {value}.")
            self.emit("take", by="human", value=value)
            return False
        g.drop()
        self.say("Fair enough. That one's mine.")
        self.emit("drop", by="human")
        return True

    def _slide_cube(self, to: str) -> None:
        """Move the cube over, going by where the camera sees it, and make sure it went."""
        for attempt in range(3):
            c = self.per.cube(self._frame())
            if (c is not None and c.where == to) or (c is None and attempt):
                break  # it's there (or I can't see it, and take my word for it)
            if attempt == 2:
                self.ask_for_help("I can't get hold of the cube. Could you slide it over to your side and press done?")
                break
            self.table.move_cube(self.cube_where, to, None if c is None or c.where == "unknown" else c.xy)
            self.table.park()
        self.cube_where = to

    # ------------------------------------------------------------------ human's turn
    def human_turn(self) -> None:
        g = self.game
        stats = TurnStats("human", game=self.games_started)
        self.turns.append(stats)
        t0 = self.clock()
        frames_before = 0
        if g.dice is None:
            self.phase = Phase.HUMAN_CUBE_OR_ROLL
            self.emit("your_turn")
            outcome = self.wait_for_roll_or_double()
            if outcome == "game_over":
                return
            d = outcome
            g.roll(*d)
            self.emit("roll", by="human", dice=list(d))
        stats.dice = tuple(g.dice)
        plays = g.legal_plays()
        if len(plays) == 1 and not plays[0].submoves:
            self.say(f"{g.dice[0]}-{g.dice[1]}: no legal move for you, sorry.")
            g.play(plays[0])
            self.emit("move", by="human", play="", text="no move")
            return
        self.phase = Phase.HUMAN_MOVE
        play, conf, frames = self.watch_human_move()
        frames_before += frames
        text = format_play(play.submoves)
        stats.play, stats.confidence, stats.frames = text, conf, frames_before
        before_w, before_b = self._sides()
        g.play(play)
        stats.seconds = self.clock() - t0
        self.say(f"You played {text}.", play=text)
        self.emit("move", by="human", play=text, confidence=round(conf, 4), dice=list(stats.dice),
                  before=[list(before_w), list(before_b)])

    def wait_for_roll_or_double(self):
        """Wait until the human rolls (new dice in the tray) or doubles."""
        g = self.game
        last = [tuple(np.round(xy, 0)) for xy in self.dice_xy]
        for _ in range(self.cfg.max_frames):
            ev = self.io.poll()
            if ev is not None and ev.kind == "double":
                if g.match.doubling_allowed() and g.cube.can_double(self.human_color):
                    if self.human_double():
                        return "game_over"
                    continue
                self.say("You can't double right now.")
            if ev is not None and ev.kind == "resign":
                if self.consider_resignation(ev.data.get("level", 1)):
                    return "game_over"
            img = self._frame()
            r = self.per.dice(img)
            now = [tuple(np.round(d.xy, 0)) for d in r.dice]
            if len(r.dice) == 2 and _moved(last, now):
                try:
                    return self.read_dice("human")
                except _Cocked:
                    self.say("One's cocked. Roll again please.")
                    last = now
        raise NeedHelp("waited too long for a roll")

    def human_double(self) -> bool:
        g = self.game
        g.double()
        value = g.cube.value * 2
        self.emit("double", by="human", value=value)
        if self.robot.should_take(g):
            g.take()
            # The human turned the cube and slid it over; it stays on my side.
            self.cube_where = "robot"
            self.say(f"I take. The cube's on {value}.")
            self.emit("take", by="robot", value=value)
            return False
        g.drop()
        self.say("I'll pass on that one. Your game.")
        self.emit("drop", by="robot")
        return True

    def consider_resignation(self, level: int) -> bool:
        """Accept a resignation if it gives me at least what I expect to win."""
        from ..core.position import GameResult

        g = self.game
        pos = g.position(self.robot_color)
        if g.turn is not self.robot_color:
            # evaluate() is from the side to move; flip it when it's the human's turn
            probs = self.robot.engine.evaluate(g.position(self.human_color), cube_context(g, self.human_color)).flip()
        else:
            probs = self.robot.engine.evaluate(pos, cube_context(g, self.robot_color))
        expected = probs.equity  # cubeless points per cube unit if we play on
        if level >= expected - 0.02:
            g.resign(self.human_color, GameResult(level))
            g.accept_resignation()
            self.say("I accept. Thanks for the game.")
            return True
        self.say("No thanks, I'd rather play it out.")
        return False

    def _equities(self, pos: Position, dice) -> dict | None:
        if self.prior_engine is None:
            return None
        try:
            ranked = self.prior_engine.rank_plays(pos, dice, cube_context(self.game, self.human_color))
        except Exception:
            return None
        return {m.play.result: float(m.equity) for m in ranked}

    def watch_human_move(self) -> tuple[Play, float, int]:
        g = self.game
        w, b = self._sides()
        pos = g.position(self.human_color)
        equities = self._equities(pos, g.dice)
        # The reference for spotting hands is the last frame from before this phase
        # (the dice read): by the time I look again the human may be reaching in.
        img = self._last_img if self._last_img is not None else self._frame()
        self.per.hands.set_background(img)
        streak: tuple | None = None
        streak_n = 0
        static_without_move = 0
        said_illegal = False
        for frame in range(1, self.cfg.max_frames + 1):
            img = self._frame()
            hands = self.per.hands.watch(img)
            ev = self.io.poll()
            done = ev is not None and ev.kind == "done"
            if hands and not done:
                streak, streak_n = None, 0
                continue
            view = self.per.board(img)
            if _in_flux(view.observation) and not done:
                # Two colours on one point: a hit half done. Nothing to judge yet.
                streak, streak_n = None, 0
                continue
            est = self.per.estimator.after_roll(w, b, self.human_color, g.dice, view.observation,
                                                equities=equities, temperature=self.cfg.prior_temperature)
            best = est.best
            key = (best.white, best.black)
            if best.label == "move" and not done and not self.per.estimator.explains(best, view.observation, self.cfg.fit_margin):
                # Most likely legal move, but the picture fits some other arrangement of
                # 30 checkers much better: something is half done in a way I didn't model.
                streak, streak_n = None, 0
                continue
            if best.label == "move" and (est.confidence >= self.cfg.accept_confidence or (done and est.confidence > 0.6)):
                streak_n = streak_n + 1 if key == streak else 1
                streak = key
                if streak_n >= self.cfg.stable_frames or done:
                    return best.play, est.confidence, frame
                continue
            streak, streak_n = None, 0
            static_without_move += 1
            # Does anything legal fit at all, or is that an illegal (or mis-set) move?
            if not said_illegal and static_without_move >= 3:
                rw, rb, _ = self.per.estimator.resync(view.observation)
                free = self.per.estimator.loglik(rw, rb, view.observation)
                if free - (best.log_lik) > self.cfg.illegal_margin and best.label != "partial":
                    self.say(f"That doesn't look like a legal {g.dice[0]}-{g.dice[1]} to me. Could you check it?")
                    said_illegal = True
            if static_without_move >= self.cfg.ask_after_static or done:
                choice = self.ask_which_move(est)
                if choice is not None:
                    return choice, est.confidence, frame
                static_without_move = 0
        raise NeedHelp("never saw a complete move")

    def ask_which_move(self, est) -> Play | None:
        moves = [c for c in est.candidates if c.label == "move"][:3]
        if not moves:
            return None
        opts = [format_play(c.play.submoves) for c in moves] + ["not yet"]
        self._intervened("which_move", "Which move did you play?")
        ans = self.io.ask("Which move did you play?", opts)
        for c, o in zip(moves, opts):
            if ans == o:
                return c.play
        return None

    def _arm_blocked(self) -> bool:
        """The arm has been held up for a while by something in its path. Usually that's
        a hand that will move, but it can be a checker knocked into the way or a die
        that bounced out of the tray, which never will. Ask, and if the human says the
        way is clear, take the table as it looks now as the new normal."""
        prev = self.phase
        self.phase = Phase.WAIT_HELP
        text = "Something has been in my way for a while. Could you clear my path and press done?"
        self._intervened("blocked", text)
        # Mid-move the board is half way between two positions, so no expected board.
        self.emit("help", text=text, expected=None)
        ans = self.io.ask(text, ["done"])
        self.phase = prev
        if ans != "done":
            return False
        img = self.table.capture()
        if img is not None:
            self.per.hands.set_background(img)
        return True

    def ask_for_help(self, text: str, expected: tuple | None = None) -> None:
        """Stop and ask the human to sort something out by hand. `expected` is the
        board as it should be once they have (for the side screen, and the simulator)."""
        prev = self.phase
        self.phase = Phase.WAIT_HELP
        if expected is None and self.game is not None:
            expected = self._sides()
        self._intervened("help", text)
        self.emit("help", text=text, expected=None if expected is None else (list(expected[0]), list(expected[1])))
        ans = self.io.ask(text, ["done"])
        if ans != "done":
            raise NeedHelp(text)
        self.phase = prev

    def _intervened(self, kind: str, text: str) -> None:
        self.interventions.append({"t": round(self.clock() - self.started, 2), "game": self.games_started,
                                   "kind": kind, "text": text})
        if self.turns:
            self.turns[-1].helps += 1

    # ------------------------------------------------------------------ records
    def telemetry(self) -> list[dict]:
        return [t.__dict__ for t in self.turns]

    def session_record(self) -> dict:
        """What the turn telemetry doesn't hold: the dice, the interventions, and how
        long the whole session ran. See eval/session_report.py."""
        return {"started": self.started, "seconds": round(self.clock() - self.started, 2),
                "games_started": self.games_started,
                "games_finished": self.games_finished,
                "robot": self.robot_color.name.lower(), "throws": self.throws,
                "interventions": self.interventions}

    def save_run(self, directory, stem: str) -> tuple:
        """`<stem>-turns.jsonl` and `<stem>-session.json` in `directory`."""
        from pathlib import Path

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        turns, session = d / f"{stem}-turns.jsonl", d / f"{stem}-session.json"
        self.save_telemetry(turns)
        session.write_text(json.dumps(self.session_record(), indent=1))
        return turns, session

    def save_telemetry(self, path) -> None:
        with open(path, "w") as f:
            for t in self.turns:
                d = dict(t.__dict__)
                if isinstance(d.get("confidence"), float) and math.isnan(d["confidence"]):
                    d["confidence"] = None
                f.write(json.dumps(d) + "\n")


class _Cocked(Exception):
    pass


def _after(white, black, mover: Color, play: Play) -> tuple[tuple[int, ...], tuple[int, ...]]:
    r = play.result
    return (r.me, r.opp) if mover is Color.WHITE else (r.opp, r.me)


def _in_flux(obs) -> bool:
    return any(k[0] == "point" and v[0] and v[1] for k, v in obs.counts.items())


def _moved(before: list, now: list, tol: float = 4.0) -> bool:
    if len(before) != len(now):
        return True
    a = sorted(before)
    b = sorted(now)
    return any(math.dist(p, q) > tol for p, q in zip(a, b))


__all__ = ["GameManager", "ManagerConfig", "NeedHelp", "Phase"]
