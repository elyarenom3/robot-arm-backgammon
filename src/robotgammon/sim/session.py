"""Whole games on the simulated table: the real game manager, the real arm controller
and planner, a simulated human, and either the real camera pipeline on rendered
frames or ground truth from the simulator (much faster, for long runs).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.position import Color
from ..manager.fsm import GameManager, ManagerConfig, NeedHelp
from ..manager.interaction import QueueInteraction
from ..manager.table import Table
from ..perception.board_state import BoardStateEstimator, Observation, region_keys
from ..perception.cube import CubeReading
from ..perception.detect import Detection
from ..perception.dice import DiceReading, DieReading
from ..perception.slots import find_in_slot
from ..play.players import EnginePlayer
from ..records.log import MatchLog
from ..rig.geometry import BoardGeometry
from .human import SimHuman
from .rig import SimRig, build_sim_rig
from .world import SimWorld


class SimTable(Table):
    """Every capture lets the simulated human take a step, then (in render mode) draws
    the table as the overhead camera would see it."""

    def __init__(self, rig: SimRig, human: SimHuman | None = None, renderer=None, style=None, seed: int = 0):
        self.rig = rig
        self.geom = rig.geom
        self.manip = rig.manip
        self.human = human
        self.renderer = renderer
        self.style = style
        self.rng = np.random.default_rng(seed)
        self.frames = 0
        self.drawing = 0.0  # seconds spent making pictures, which a real camera doesn't cost me

    def capture(self):
        t0 = time.time()
        try:
            return self._capture()
        finally:
            self.drawing += time.time() - t0

    def _capture(self):
        self.frames += 1
        if self.human is not None:
            self.human.step()
        if self.renderer is None:
            return None
        return self.renderer.render(self.rig.world.snapshot(), self.style, self.rng)

    def wait(self, seconds: float) -> None:
        pass


class _OracleHands:
    def __init__(self, world: SimWorld):
        self.world = world

    def set_background(self, img) -> None:
        pass

    def regions(self, img, ignore_mask=None) -> list:
        return [h.copy() for h in self.world.hands]

    def watch(self, img) -> list:
        return self.regions(img)

    def path_clear(self, path_xy, regions=None) -> bool:
        return not self.world.hands


@dataclass
class _OracleView:
    observation: Observation
    detections: list = field(default_factory=list)


class OraclePerception:
    """Perception from the simulator's ground truth, with the same interface as the
    camera pipeline. `miss_rate` drops visible checkers at random so the estimator still
    has something to do."""

    def __init__(self, world: SimWorld, geom: BoardGeometry, miss_rate: float = 0.0, locate_noise: float = 0.3,
                 seed: int = 0):
        self.world = world
        self.geom = geom
        self.estimator = BoardStateEstimator(geom)
        self.hands = _OracleHands(world)
        self.miss_rate = miss_rate
        self.locate_noise = locate_noise
        self.rng = np.random.default_rng(seed)
        self.last_view = None

    def _visible(self):
        cs = [c for c in self.world.checkers if c is not self.world.held]
        out = []
        for c in cs:
            covered = any(o is not c and o.pos[2] > c.pos[2] + 1.0 and np.linalg.norm(o.pos[:2] - c.pos[:2]) < 0.5 * self.geom.cd
                          for o in cs)
            if not covered:
                out.append(c)
        return out

    def board(self, img=None) -> _OracleView:
        counts = {k: [0, 0] for k in region_keys(self.geom)}
        stray = 0
        dets = []
        for c in self._visible():
            if self.miss_rate and self.rng.random() < self.miss_rate:
                continue
            xy = c.pos[:2] + self.rng.normal(0, self.locate_noise, 2)
            where, idx = self.geom.locate(c.pos[0], c.pos[1])
            dets.append(Detection(float(xy[0]), float(xy[1]), 1.0 if c.color is Color.WHITE else 0.0, 1.0, (where, idx)))
            ci = 0 if c.color is Color.WHITE else 1
            if where == "point":
                counts[("point", idx)][ci] += 1
            elif where == "bar":
                counts[("bar", c.color)][ci] += 1
            elif where == "off":
                counts[("off", self.geom.robot_color)][ci] += 1
            elif self.world._in_human_off(c.pos):
                counts[("off", self.geom.robot_color.other)][ci] += 1
            else:
                stray += 1
        view = _OracleView(Observation({k: (v[0], v[1]) for k, v in counts.items()}, stray), dets)
        self.last_view = view
        return view

    def dice(self, img=None) -> DiceReading:
        out = []
        for d in self.world.dice:
            if d is self.world.held:
                continue
            x, y = d.top(self.world.die_size)[0]  # like the camera, I see a cocked die's top face
            out.append(DieReading(d.value, (float(x), float(y)), d.cocked, 1.0))
        return DiceReading(out)

    def cube(self, img=None) -> CubeReading:
        c = self.world.cube
        where = "unknown"
        for name in ("centre", "robot", "human"):
            if np.linalg.norm(c.pos[:2] - self.geom.cube_pose(name).xy()) < 60:
                where = name
        return CubeReading(c.value, where, (float(c.pos[0]), float(c.pos[1])))

    def hidden(self, xy, z: float = 0.0) -> bool:
        """Would the arm be in front of this spot, seen from straight above?"""
        base = self.world.mount.base_xy
        tip = self.world.tip()[:2]
        ab = tip - base
        t = float(np.clip((np.asarray(xy, float)[:2] - base) @ ab / max(1e-9, ab @ ab), 0.0, 1.0))
        return float(np.linalg.norm(base + t * ab - np.asarray(xy, float)[:2])) < 55.0 + self.geom.cd / 2

    def locate(self, slot, color, view=None, near=None):
        """Found the way the camera pipeline finds it, so that a game without a camera trips
        over the same things."""
        found = find_in_slot(self.geom, (view or self.board()).detections, color, slot, near)
        return None if found is None else np.array([found[0].x, found[0].y, found[1]])


@dataclass
class SessionResult:
    score: dict
    games: int
    seconds: float
    robot_turns: int
    human_turns: int
    transfers: int
    corrections: int
    human_frames_median: float
    misreads: int
    help_requests: int
    table_problems: dict
    transcript: list
    telemetry: list

    def summary(self) -> str:
        return (f"{self.games} game(s) in {self.seconds:.0f} s; score robot {self.score['robot']} - human {self.score['human']}; "
                f"{self.robot_turns} robot turns, {self.transfers} checker transfers, {self.corrections} corrections; "
                f"{self.human_turns} human turns read (median {self.human_frames_median:.0f} frames), "
                f"{self.misreads} misread(s), {self.help_requests} call(s) for help")


def make_sim_session(seed: int = 0, robot_engine=None, human_engine=None, perception: str = "oracle",
                     miss_rate: float = 0.0, rig: SimRig | None = None, pause_prob: float = 0.3,
                     config: ManagerConfig | None = None, prior_engine=None, use_cnn: bool = False,
                     robot_player: EnginePlayer | None = None, human_player: EnginePlayer | None = None):
    from ..engine import make_engine

    rig = rig or build_sim_rig(seed=seed)
    geom = rig.geom
    robot_color = geom.robot_color
    robot = robot_player or EnginePlayer(robot_engine or make_engine("heuristic"), name="robot")
    human_player = human_player or EnginePlayer(human_engine or make_engine("heuristic"), name="human")
    human_holder: dict = {}

    def answerer(question, options):
        return human_holder["h"].answer(question, options)

    io = QueueInteraction(answerer=answerer)
    human = SimHuman(rig.world, geom, human_player, robot_color.other, io, seed=seed + 7, pause_prob=pause_prob)
    human_holder["h"] = human
    if perception == "render":
        from ..perception.pipeline import Perception
        from ..perception.render import Renderer
        from ..rig.live import watch_for_hands

        renderer = Renderer(geom)
        per = Perception(geom, renderer.cam, use_cnn=use_cnn)
        table = SimTable(rig, human, renderer, seed=seed)
        # The arm looks before it moves, through the rendered camera, like the real one.
        watch_for_hands(rig.ctl, per.hands, renderer.cam, table.latest)
    else:
        per = OraclePerception(rig.world, geom, miss_rate=miss_rate, seed=seed)
        table = SimTable(rig, human, None, seed=seed)
        rig.ctl.is_clear = None
    cfg = config or ManagerConfig(robot_color=robot_color)
    log = MatchLog(length=0, white_name="robot" if robot_color is Color.WHITE else "human",
                   black_name="human" if robot_color is Color.WHITE else "robot")
    mgr = GameManager(table, per, robot, io, cfg, prior_engine=prior_engine, log=log)
    # Turns take what the computing takes plus what the real arm would: the simulated
    # arm keeps its own clock at the real one's speed instead of sleeping. Drawing the
    # camera's pictures isn't the robot's computing, so that comes off.
    mgr.clock = lambda: time.time() - table.drawing + rig.arm.clock
    mgr.started = mgr.clock()
    human.attach(mgr)
    rig.world.set_position(_initial(), _initial(), sloppiness=1.0)
    rig.world.set_dice([3, 5])
    rig.world.hands = []
    rig.world.cube.value = 1
    rig.world.cube.pos = np.array([*geom.cube_pose("centre").xy(), 0.0])
    return mgr, human, table, rig


def _initial():
    from ..core.position import INITIAL_SIDE

    return INITIAL_SIDE


def play_sim_match(mgr: GameManager, human: SimHuman, table: SimTable, length: int = 1, max_games: int = 1,
                   use_cube: bool = True) -> SessionResult:
    t0 = time.time()
    misreads = 0
    helps = 0

    def watch(event, payload):
        nonlocal misreads, helps
        if event == "move" and payload.get("by") == "human" and payload.get("play") != human.last_play and payload.get("play"):
            misreads += 1
        if event == "help":
            helps += 1

    mgr.listeners.append(watch)
    mgr.log.length = length
    match = mgr.play_match(length, use_cube=use_cube, max_games=max_games)
    rc = mgr.robot_color
    tele = mgr.telemetry()
    robot_turns = [t for t in tele if t["color"] == "robot"]
    human_turns = [t for t in tele if t["color"] == "human"]
    frames = [t["frames"] for t in human_turns if t["frames"]]
    _, _, problems = mgr.table.rig.world.counts()
    return SessionResult(
        score={"robot": match.score[rc], "human": match.score[rc.other]},
        games=match.games_played,
        seconds=time.time() - t0,
        robot_turns=len(robot_turns),
        human_turns=len(human_turns),
        transfers=sum(t["transfers"] for t in robot_turns),
        corrections=sum(t["corrections"] for t in robot_turns),
        human_frames_median=float(np.median(frames)) if frames else 0.0,
        misreads=misreads,
        help_requests=helps,
        table_problems={k: len(v) for k, v in problems.items()},
        transcript=list(mgr.io.transcript),
        telemetry=tele,
    )


def run_sim_session(args) -> int:
    """`robotgammon sim`: play matches on the simulated rig and save logs and telemetry."""
    from ..engine import make_engine

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("building and calibrating the simulated rig...")
    rig = build_sim_rig(seed=args.seed, fast=False)  # the speeds in rig.yaml, so the turn times mean something
    ui = None
    total = 0
    for i in range(args.games):
        mgr, human, table, rig = make_sim_session(seed=args.seed + i, robot_engine=make_engine(args.robot_engine),
                                                  human_engine=make_engine(args.human_engine),
                                                  perception=args.perception, rig=rig,
                                                  prior_engine=make_engine("heuristic"),
                                                  use_cnn=not getattr(args, "no_cnn", False))
        if getattr(args, "ui", False):
            if ui is None:
                from ..ui.server import SideScreen

                ui = SideScreen()
                ui.start()
                print(f"side screen on {ui.url}")
            mgr.listeners.append(ui.publish)
        mgr.listeners.append(_printer)
        from ..ui.postgame import PostGameReport

        PostGameReport(mgr.prior_engine).attach(mgr)
        try:
            res = play_sim_match(mgr, human, table, length=args.length)
        except NeedHelp as e:
            print(f"match {i + 1}: stopped, the robot needed help it didn't get: {e}")
            mgr.save_run(out, f"sim-{args.seed + i:03d}")
            continue
        total += 1
        print(f"match {i + 1}: {res.summary()}")
        stem = f"sim-{args.seed + i:03d}"
        mgr.log.save(out, stem)
        mgr.save_run(out, stem)
        (out / f"{stem}.json").write_text(json.dumps({k: v for k, v in res.__dict__.items() if k != "transcript"},
                                                     indent=1, default=str))
    if ui is not None:
        ui.stop()
    return 0 if total == args.games else 1


def _printer(event: str, payload: dict) -> None:
    if event == "say":
        print(f"  robot: {payload['text']}")
