"""Whole games through the game manager on the simulated table.

These use ground-truth perception (with dropped detections) so they run in seconds;
the camera pipeline in the loop is exercised by the slow test at the bottom and by
`robotgammon sim --perception render`."""

import math
import time

import numpy as np
import pytest

from robotgammon.core.game import Game
from robotgammon.core.match import MatchState
from robotgammon.core.moves import legal_plays
from robotgammon.core.position import Color, Position
from robotgammon.engine.simple import HeuristicEngine
from robotgammon.manip.executor import Executor, clear_of
from robotgammon.manip.planner import Transfer, plan_play
from robotgammon.play.players import EnginePlayer
from robotgammon.rig.geometry import Place, Slot
from robotgammon.sim.rig import build_sim_rig
from robotgammon.sim.session import make_sim_session, play_sim_match


@pytest.fixture(scope="module")
def rig():
    return build_sim_rig(seed=0)


def _board_matches_game(mgr, world) -> bool:
    w, b, problems = world.counts()
    return (tuple(w), tuple(b)) == (mgr.game.white, mgr.game.black) and not problems["tilted"]


def test_full_match_with_dropped_detections(rig):
    mgr, human, table, rig = make_sim_session(seed=3, perception="oracle", miss_rate=0.03, rig=rig)
    res = play_sim_match(mgr, human, table, length=3)
    assert max(res.score.values()) >= 3
    assert res.misreads == 0
    assert res.robot_turns > 10 and res.transfers > 20
    assert _board_matches_game(mgr, rig.world)
    # every human move was spoken back
    said = [t for who, t in mgr.io.transcript if who == "robot" and t.startswith("You played")]
    assert len(said) >= res.human_turns - sum(1 for t in res.telemetry if t["color"] == "human" and not t["play"])


def test_half_finished_moves_are_waited_out(rig):
    """The human takes their hand away between every checker. The robot must never
    take the half-way position for the move."""
    mgr, human, table, rig = make_sim_session(seed=5, perception="oracle", miss_rate=0.02, rig=rig, pause_prob=1.0)
    res = play_sim_match(mgr, human, table, length=1)
    assert human.stats["pauses"] > 5
    assert res.misreads == 0
    assert _board_matches_game(mgr, rig.world)


class _Doubler(EnginePlayer):
    def should_double(self, game):
        return game.cube.can_double(game.turn) and game.cube.value == 1


class _Passer(EnginePlayer):
    def should_double(self, game):
        return False

    def should_take(self, game):
        return False


class _Taker(EnginePlayer):
    def should_double(self, game):
        return False

    def should_take(self, game):
        return True


def test_robot_double_dropped(rig):
    robot = _Doubler(HeuristicEngine(), name="robot")
    human = _Passer(HeuristicEngine(), name="human")
    events = []
    mgr, h, table, rig = make_sim_session(seed=1, rig=rig, robot_player=robot, human_player=human)
    mgr.listeners.append(lambda e, p: events.append((e, p.get("by"))))
    res = play_sim_match(mgr, h, table, length=0, max_games=1)
    assert ("double", "robot") in events and ("drop", "human") in events
    assert res.score == {"robot": 1, "human": 0}
    # I slid the cube over to the human's side when I doubled.
    assert np.linalg.norm(rig.world.cube.pos[:2] - rig.geom.cube_pose("human").xy()) < 5


def test_human_double_taken(rig):
    robot = _Taker(HeuristicEngine(), name="robot")
    human = _Doubler(HeuristicEngine(), name="human")
    events = []
    mgr, h, table, rig = make_sim_session(seed=2, rig=rig, robot_player=robot, human_player=human)
    mgr.listeners.append(lambda e, p: events.append((e, p.get("by"))))
    play_sim_match(mgr, h, table, length=0, max_games=1)
    assert ("double", "human") in events and ("take", "robot") in events
    g = mgr.game
    assert g.is_over and g.cube.value == 2 and g.cube.owner is mgr.robot_color
    assert g.points % 2 == 0
    assert rig.world.cube.value == 2


def test_transit_swings_round_the_base(rig):
    """From the dice tower to the far corner of the board the straight line passes
    right over the arm's own base; the controller has to go round it."""
    ctl = rig.ctl
    sent = []
    orig = rig.arm.move_to

    def spy(x, y, z, *a, **k):
        sent.append((x, y))
        return orig(x, y, z, *a, **k)

    rig.arm.move_to = spy
    try:
        m = rig.geom.tower_mouth()
        ctl.move_to(np.array([m.x, m.y, m.z + 12.0]))
        ctl.lift()
        sent.clear()
        far = rig.geom.pose(Slot(Place.POINT, 24, 0, Color.BLACK)).xy()
        ctl.move_to(np.array([far[0], far[1], 30.0]))
    finally:
        rig.arm.move_to = orig
    r = [math.hypot(x, y) for x, y in sent]
    assert min(r) > 90.0


def test_the_swing_is_one_smooth_move(rig):
    ctl = rig.ctl
    start, goal = np.array([60.0, -100.0, 60.0]), np.array([400.0, -95.0, 60.0])
    ctl.move_to([start[0], start[1], 0.0], descend=False)
    ctl.line(start, adapt=True)
    sent = []
    ctl.on_send.append(lambda cur, g: sent.append(cur.copy()))
    try:
        ctl.transit(goal, ctl.pitch_for(goal))
    finally:
        ctl.on_send.pop()
    assert ctl.log[-1][0] == "swing"
    assert sent[-1][:3] == pytest.approx(goal)
    steps = np.linalg.norm(np.diff([s[:3] for s in sent], axis=0), axis=1)
    assert steps.max() <= ctl.limits.v_max / ctl.limits.rate_hz * 1.1
    # It speeds up once and slows down once: no stopping at corners on the way.
    middle = steps[len(steps) // 4: -len(steps) // 4]
    assert middle.min() > 0.5 * middle.max()


def test_a_hand_stops_the_swing_half_way(rig):
    ctl = rig.ctl
    start, goal = np.array([60.0, -100.0, 60.0]), np.array([400.0, -95.0, 60.0])
    ctl.move_to([start[0], start[1], 0.0], descend=False)
    ctl.line(start, adapt=True)
    looks = []

    def is_clear(path):
        looks.append(np.array(path))
        return len(looks) not in (4, 5)  # somebody reaches in, and takes their hand away again

    ctl.is_clear, n = is_clear, len(ctl.log)
    try:
        ctl.transit(goal, ctl.pitch_for(goal))
    finally:
        ctl.is_clear = None
    assert [e[0] for e in ctl.log[n:]] == ["pause", "resume", "swing"]
    assert ctl.current[:3] == pytest.approx(goal)
    assert all(np.allclose(p[-1], goal[:2]) for p in looks)  # it always looked as far as where it's going


def test_clear_of_keeps_off_a_crowding_neighbour():
    cd = 35.0
    slot = np.array([100.0, 100.0])
    neighbour = np.array([100.0, 100.0 - cd + 3.0])  # left 3 mm into my slot
    out = clear_of(slot, [neighbour], cd)
    assert np.linalg.norm(out - neighbour) >= cd - 1e-9  # touching, not overlapping
    assert np.linalg.norm(out - slot) <= 3.0 + 1e-9
    # Nothing nearby: stays put. Something far into the slot: moves at most 3 mm.
    assert np.allclose(clear_of(slot, [np.array([300.0, 300.0])], cd), slot)
    assert np.linalg.norm(clear_of(slot, [np.array([100.0, 100.0 - cd + 9.0])], cd) - slot) <= 3.0 + 1e-9


def test_picks_a_checker_riding_one_layer_up(rig):
    from robotgammon.core.position import INITIAL_SIDE
    from robotgammon.sim.world import Checker

    w = rig.world
    w.set_position(INITIAL_SIDE, INITIAL_SIDE)
    w.squashed.clear()
    src = Slot(Place.POINT, 6, 4, Color.WHITE)  # top of the five on my 6-point
    top = w.find_checker(src, Color.WHITE)
    # Someone slid an extra checker under it: it now sits a layer higher than the
    # game record says, and the cup lands on it 11 mm early.
    under = Checker(Color.WHITE, top.pos.copy(), uid=999, thickness=w.ct)
    top.pos = top.pos + np.array([0.0, 0.0, w.ct])
    w.checkers.append(under)
    ex = Executor(rig.manip, lambda slot, color: np.array([*w.find_checker(slot, color).pos[:2], rig.geom.pose(slot).z]))
    res = ex.run_one(Transfer(Color.WHITE, src, Slot(Place.POINT, 3, 0, Color.WHITE), "move"))
    assert res.attempts == 1
    assert w.squashed and max(w.squashed) < w.ct  # it did press hard, though
    assert w.find_checker(Slot(Place.POINT, 3, 0, Color.WHITE), Color.WHITE) is top


def test_a_hit_checker_goes_where_the_bar_is_free(rig):
    """The human hit me, and left my checker just where I put theirs. I come in from the
    bar and hit them back: theirs mustn't land on top of mine."""
    mgr, human, table, rig = make_sim_session(seed=0, perception="oracle", rig=rig)
    geom, world = rig.geom, rig.world
    theirs = [geom.pose(Slot(Place.BAR, 1, k, Color.BLACK)).xy() for k in range(3)]
    dst = Slot(Place.BAR, 1, 0, Color.BLACK)
    assert mgr._free_on_the_bar(dst, []) == pytest.approx(theirs[0])
    assert mgr._free_on_the_bar(dst, [theirs[0] + [1.0, 3.0]]) == pytest.approx(theirs[2])
    white = [0] * 25
    white[5], white[24] = 14, 1
    black = [0] * 25
    black[4], black[5] = 1, 14  # a blot on my 20 point
    world.set_position(white, black)
    mine = next(c for c in world.checkers if c.color is Color.WHITE and geom.locate(*c.pos[:2])[0] == "bar")
    mine.pos[:2] = theirs[0] + [1.0, 3.0]
    play = next(p for p in legal_plays(Position(tuple(white), tuple(black)), 5, 3) if any(s.hit for s in p.submoves))
    transfers = plan_play(white, black, Color.WHITE, play, geom)
    view = mgr.per.board(None)
    ex = Executor(rig.manip, lambda slot, color: mgr.per.locate(slot, color, view), verify_every=False,
                  place_adjust=mgr._placement_adjuster(view))
    ex.run(transfers)
    w, b, problems = world.counts()
    assert tuple(w) == tuple(play.result.me) and tuple(b) == tuple(play.result.opp)
    assert not problems["tilted"]


@pytest.mark.parametrize("left_at", [[116.0], [80.0], [116.0, 76.0], [98.0, 270.0, 310.0], [35.0, 112.0, 262.0, 330.0]])
def test_my_turn_comes_off_the_bar_wherever_they_left_me(rig, left_at):
    """Near a slot I wouldn't be using yet, or more of them than I have slots for, all flat."""
    mgr, human, table, rig = make_sim_session(seed=0, perception="oracle", rig=rig)
    w, n = rig.world, len(left_at)
    white, black = [0] * 25, [0] * 25
    white[5], white[7], white[24] = 8, 7 - n, n
    black[0], black[2] = 8, 7
    w.set_position(white, black)
    on_bar = [c for c in w.checkers if c.color is Color.WHITE and rig.geom.locate(*c.pos[:2])[0] == "bar"]
    for c, y in zip(on_bar, left_at, strict=True):
        c.pos[:] = rig.geom.bar_x, y, 0.0
    w.squashed.clear()
    mgr.game = Game(match=MatchState(length=1), white=tuple(white), black=tuple(black), turn=Color.WHITE, dice=(4, 5))
    mgr.robot_turn()
    turn = mgr.turns[-1]
    assert not mgr.interventions and turn.corrections == 0
    assert turn.picks == [1] * len(turn.picks) and None not in turn.place_errors
    assert max(w.squashed, default=0.0) < 3.0
    assert _board_matches_game(mgr, w)


def test_drawing_the_picture_isnt_charged_to_the_robots_turn(rig):
    mgr, human, table, rig = make_sim_session(seed=0, perception="oracle", rig=rig)

    class Slow:
        def render(self, *a):
            time.sleep(0.2)
            return "picture"

    table.renderer = Slow()
    t0 = mgr.clock()
    assert table.capture() == "picture"
    rig.arm.wait(3.0)
    assert mgr.clock() - t0 == pytest.approx(3.0, abs=0.1)


@pytest.mark.slow
def test_one_game_with_the_camera_in_the_loop(rig):
    pytest.importorskip("cv2")
    mgr, human, table, rig = make_sim_session(seed=0, perception="render", rig=rig)
    res = play_sim_match(mgr, human, table, length=1)
    assert res.misreads == 0
    assert _board_matches_game(mgr, rig.world)


def test_robot_asks_when_every_roll_looks_cocked(rig):
    """If the dice reader calls a die cocked roll after roll, the robot asks the person
    to lay the dice flat, and failing that, what they show, instead of giving up."""
    mgr, human, table, rig = make_sim_session(seed=5, perception="oracle", rig=rig)
    honest = mgr.per.dice

    def always_cocked(img):
        r = honest(img)
        for d in r.dice:
            d.cocked = True
        return r

    mgr.per.dice = always_cocked
    a, b = mgr.robot_roll()
    assert sorted((a, b)) == sorted(d.value for d in rig.world.dice)
    said = " ".join(t for _, t in mgr.io.transcript)
    assert "lay both dice flat" in said and "What do they say?" in said
    assert not any(d.cocked for d in rig.world.dice)


def test_robot_asks_when_its_path_stays_blocked(rig):
    """Something that never moves (a checker knocked into the way, a die out of the
    tray) used to end the match once the interlock timed out. Now the robot asks
    for the way to be cleared and carries on."""
    mgr, human, table, rig = make_sim_session(seed=6, perception="oracle", rig=rig)
    ctl, world = rig.ctl, rig.world
    old_timeout = ctl.pause_timeout
    ctl.pause_timeout = 0.5
    ctl.is_clear = lambda path: not world.hands
    blocked = {"done": False}

    def block(event, payload):
        if event == "say" and "I play" in payload.get("text", "") and not blocked["done"]:
            blocked["done"] = True
            world.hands = [np.array([[0.0, 0.0], [500.0, 0.0], [500.0, 400.0], [0.0, 400.0]])]

    mgr.listeners.append(block)
    try:
        result = play_sim_match(mgr, human, table, length=1)
    finally:
        ctl.pause_timeout = old_timeout
        ctl.is_clear = None
    assert blocked["done"] and result.games == 1
    said = " ".join(t for _, t in mgr.io.transcript)
    assert "in my way" in said
    assert any(e[0] == "blocked, told to carry on" for e in ctl.log)


def test_session_files_hold_the_metrics(rig, tmp_path):
    """A simulated game leaves behind what the session report needs: per-checker pick
    tries, placement errors and timings, every dice throw, and the interventions. The
    report reads them back with the match record and scores the human's play."""
    from robotgammon.eval.session_report import format_report, load_run, manipulation, system
    from robotgammon.ui.postgame import PostGameReport

    mgr, human, table, rig = make_sim_session(seed=4, perception="oracle", rig=rig)
    reports = []
    mgr.listeners.append(lambda ev, p: reports.append(p) if ev == "report" else None)
    PostGameReport(HeuristicEngine(), speak=False).attach(mgr)
    play_sim_match(mgr, human, table, length=1)
    robot = [t for t in mgr.turns if t.color == "robot" and t.transfers]
    assert robot and all(len(t.picks) == t.transfers == len(t.place_errors) == len(t.transfer_seconds)
                         for t in robot)
    assert all(t.game == 1 for t in mgr.turns)
    assert all(p >= 1 for t in robot for p in t.picks)
    # Every turn I moved in has its time split into phases, and they don't add to more than the turn.
    assert all({"think", "look", "move", "check"} <= set(t.phases) for t in robot)
    assert all(sum(t.phases.values()) <= t.seconds + 0.01 for t in robot)  # each phase is rounded to 1 ms
    rolls = sum(1 for t in mgr.turns if t.dice)
    assert len([th for th in mgr.throws if not th["cocked"]]) >= rolls  # the opening is in there too
    # one report after the game, for the simulated human (who plays the same engine)
    assert len(reports) == 1 and reports[0]["decisions"] > 0 and reports[0]["pr"] == 0.0

    mgr.log.save(tmp_path, "s")
    mgr.save_run(tmp_path, "s")
    rec = load_run(tmp_path)
    assert rec.stem == "s" and len(rec.games) == 1
    m = manipulation(rec.turns)
    assert m["picks"] == m["transfers"] == sum(t.transfers for t in robot)
    assert m["place_error_mm"]["n"] + m["place_not_found"] == m["transfers"]
    assert "move" in m["phases"] and "roll" in m["phases"]
    sy = system(rec.turns, rec.session)
    assert sy["games_started"] == sy["games_finished"] == 1
    text = format_report(rec, HeuristicEngine(), "heuristic")
    for heading in ("## Arm", "## Eyes", "## Help needed", "## Dice", "## Your play"):
        assert heading in text
    assert "Game 1: PR 0.0" in text


class _FakeCap:
    """A camera that numbers its frames, so I can tell which one I got."""

    def __init__(self, *_):
        self.n = 0
        self.released = False
        self.stalled = False

    def isOpened(self):
        return True

    def set(self, *_):
        return True

    def grab(self):
        self.n += 1
        return True

    def read(self):
        import time

        time.sleep(0.002)
        if self.stalled:
            return False, None
        self.n += 1
        return True, np.full((4, 4, 3), self.n % 256, np.uint8)

    def release(self):
        self.released = True


def test_streaming_camera_hands_over_fresh_frames(rig, monkeypatch):
    import cv2

    from robotgammon.manager.table import CameraTable

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)
    table = CameraTable(rig.geom, rig.manip, warmup=0)
    table.start_stream()
    try:
        first = table.capture()
        seen = table._seq
        second = table.capture()
        assert first is not None and second is not None
        assert table._seq >= seen + 2  # waited for a frame exposed after the ask
        assert second is not table.latest()  # the copy is mine to keep
        assert table.latest() is table._frame  # the hand check doesn't wait for a new one
        # If the camera stops delivering, an old frame isn't good enough to check for hands.
        table.cap.stalled = True
        with table._cond:
            table._frame_t -= 10.0
        monkeypatch.setattr(table, "capture", lambda: "waited for a fresh one")
        assert table.latest() == "waited for a fresh one"
    finally:
        table.close()
    assert table.cap.released and table._stream is None


def test_the_arm_gets_out_of_the_way_after_rolling(rig):
    """The roll ends with the arm over the tray. If my turn then has no move, nothing
    else moves it, and it hid the human's next roll from the camera."""
    mgr, human, table, rig = make_sim_session(seed=2, rig=rig)
    d = mgr.robot_roll()
    assert all(1 <= v <= 6 for v in d)
    assert np.linalg.norm(rig.ctl.current[:3] - rig.ctl.park_point) < 1.0
