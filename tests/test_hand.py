"""My hand: a pump and a valve on one switch, a bellows cup on the side of the gripper, and
nothing that can feel whether any of it worked."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robotgammon.arm.controller import ArmController
from robotgammon.arm.driver import RoArmM3
from robotgammon.arm.motion import MotionLimits
from robotgammon.arm.sim import REST, ArmLimitError, SimArm, SimArmParams
from robotgammon.arm.transport import MockTransport
from robotgammon.arm.vacuum import ArmSwitchVacuum, RelayVacuum
from robotgammon.core.position import INITIAL_SIDE, Color
from robotgammon.manip.confirm import PickConfirmer
from robotgammon.manip.executor import Executor
from robotgammon.manip.planner import Transfer
from robotgammon.manip.primitives import Heights, ManipulationError, Manipulator
from robotgammon.rig.config import RigConfig
from robotgammon.rig.geometry import BoardGeometry, Place, Slot
from robotgammon.rig.live import RigSetupError, connect_vacuum
from robotgammon.sim.rig import build_sim_rig, touch_off
from robotgammon.sim.session import OraclePerception, make_sim_session, play_sim_match


class FakePort:
    def __init__(self):
        self.wrote, self.closed = [], False

    def write(self, data):
        self.wrote.append(bytes(data))

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------- the switch
def test_the_lamp_socket_grips_and_drops():
    t = MockTransport()
    v = ArmSwitchVacuum(t)
    v.grip()
    v.release()
    assert t.sent == [{"T": 114, "led": 255}, {"T": 114, "led": 0}]
    assert v.holding() is None and v.wait_for_seal() is None  # it can't tell
    v.grip()
    v.close()
    assert t.sent[-1] == {"T": 114, "led": 0}  # never left running


def test_the_relay_gets_its_four_bytes():
    p = FakePort()
    v = RelayVacuum(p)
    v.grip()
    v.release()
    assert p.wrote == [b"\xa0\x01\x01\xa2", b"\xa0\x01\x00\xa1"]
    assert all(sum(b[:3]) & 0xFF == b[3] for b in p.wrote)
    v.grip()
    v.close()
    assert p.wrote[-1] == RelayVacuum.OFF and p.closed


class FakeNano:
    """Answers like hardware/firmware/vacuum/vacuum.ino: one line back for every command."""

    def __init__(self):
        self.got, self.answers = [], []
        self.pump = self.sealed = self.closed = False
        self.late = 0  # how many answers miss the timeout

    def write(self, data):
        cmd = data.decode().strip()
        self.got.append(cmd)
        if cmd == "G":
            self.pump = True
        elif cmd in ("D", "O"):
            self.pump = self.sealed = False
        kpa = -41.3 if self.pump and self.sealed else -2.0
        self.answers.append(f"kPa={kpa}\r\n" if cmd == "R" else "ok\r\n")

    def readline(self):
        if self.late:
            self.late -= 1
            return b""
        return self.answers.pop(0).encode() if self.answers else b""

    def reset_input_buffer(self):
        self.answers.clear()

    def close(self):
        self.closed = True


@pytest.fixture
def nano(monkeypatch):
    n = FakeNano()
    monkeypatch.setattr("serial.Serial", lambda port, *a, **kw: n)
    monkeypatch.setattr("robotgammon.arm.vacuum.time.sleep", lambda s: None)
    return n


def test_the_nano_knows_whether_the_cup_has_sealed(nano):
    v = connect_vacuum("serial:/dev/nano", None)
    assert v.has_sensor and not nano.pump
    v.grip()
    assert nano.pump and v.wait_for_seal(timeout=0.02) is False  # nothing under the cup
    nano.sealed = True
    assert v.wait_for_seal(timeout=0.02) is True
    v.release()
    assert nano.got[-1] == "D" and v.holding() is False
    v.grip()
    v.close()
    assert not nano.pump and nano.closed


def test_a_late_answer_from_the_nano_isnt_taken_for_the_next_one(nano):
    v = connect_vacuum("serial:/dev/nano", None)
    v.grip()
    nano.sealed = True
    nano.late = 1
    assert v.pressure() is None  # no answer in time
    nano.sealed = False  # and the checker drops off
    assert v.holding() is False


def test_the_nano_needs_a_port():
    with pytest.raises(RigSetupError, match="which port"):
        connect_vacuum("serial:", None)


def test_the_vacuum_takes_its_settings_from_the_config():
    cfg = RigConfig.load()
    cfg.raw["vacuum"] = {"duty": 200, "grip_wait": 0.5, "release_wait": 0.4}
    t = MockTransport()
    v = connect_vacuum("arm", t, cfg)
    assert t.sent == [{"T": 114, "led": 0}]  # off before anything else
    assert (v.duty, v.grip_wait, v.release_wait) == (200, 0.5, 0.4)
    v.grip()
    assert t.sent[-1] == {"T": 114, "led": 200}
    with pytest.raises(RigSetupError):
        connect_vacuum("relay:", t, cfg)
    with pytest.raises(RigSetupError):
        connect_vacuum("hoover", t, cfg)


def test_the_waits_are_on_the_arms_clock():
    """Suction on, wait, then lift; suction off, wait, then leave."""
    rig = build_sim_rig(seed=0, calibrate_arm=False)
    log = []
    wait, move, v = rig.arm.wait, rig.arm.move_to, rig.world.vacuum
    rig.arm.wait = lambda s: (log.append(("wait", round(s, 2))), wait(s))
    rig.arm.move_to = lambda *a, **k: (log.append("move"), move(*a, **k))
    grip, release = v.grip, v.release
    v.grip = lambda: (log.append("on"), grip())
    v.release = lambda: (log.append("off"), release())
    rig.manip.pick([240.0, 190.0], 11.0)
    rig.manip.place([240.0, 190.0], 11.0)
    on, off = log.index("on"), log.index("off")
    assert log[on + 1] == ("wait", 0.3) and log[on + 2] == "move"
    assert log[off + 1][0] == "wait" and log[off + 1][1] >= 0.25 and log[off + 2] == "move"


# ---------------------------------------------------------------------- the wrist
def test_the_wrist_turns_the_cup_into_line_before_it_aims():
    """At power-on the roll is 0 and the cup is off to one side, where the kinematics
    can't see it. The first move has to put that right, and not in one jump."""
    cfg = RigConfig.load()
    arm = SimArm(SimArmParams.ideal(SimArmParams().true_tool))
    arm.p.true_tool = type(arm.p.true_tool)(float(cfg["tool"]["down"]), float(cfg["tool"]["radial"]))
    ctl = ArmController.from_config(cfg, arm)
    ctl.limits = MotionLimits(v_max=400, a_max=4000, v_descend=100, rate_hz=30)
    rolls, move = [], arm.move_to
    arm.move_to = lambda *a, **k: (rolls.append(a[4]), move(*a, **k))
    goal = np.array([240.0, 200.0, 20.0])
    assert abs(arm.tool_at(0.0)[1]) > 10.0  # that's how far off it starts
    ctl.move_to(goal)
    assert np.linalg.norm(ctl.mount.arm_to_board(arm.true_tip()) - goal) < 0.1
    steps = np.diff([0.0, *rolls])
    assert steps.max() <= ctl.roll_rate / 30 + 1e-9 and rolls[-1] == pytest.approx(math.pi / 2)
    n = len(rolls)
    ctl.move_to([300.0, 200.0, 20.0])
    assert all(r == pytest.approx(math.pi / 2) for r in rolls[n:])


def test_a_leaning_cup_still_points_straight_down():
    cfg = RigConfig.load()
    cfg.raw["tool"]["cup_lean_deg"] = 12.0
    ctl = ArmController.from_config(cfg, SimArm())
    assert ctl.preferred_pitch == pytest.approx(math.radians(78))
    assert ctl.cup_tilt(ctl.preferred_pitch) == pytest.approx(0.0)


def test_the_jaw_angle_comes_from_the_config():
    cfg = RigConfig.load()
    cfg.raw["tool"]["gripper_hold"] = 2.9
    t = MockTransport(lambda c: {"T": 1051, "x": 250, "y": 0, "z": 0, "tit": 1.57, "s": 0.2, "e": 1.5})
    drv = RoArmM3(t, rate_hz=10000)
    ArmController.from_config(cfg, drv)
    drv.move_to(250, 0, 0, 1.57)
    assert t.sent[-1]["g"] == 2.9
    drv.jaw(1.6)
    assert t.sent[-1] == {"T": 106, "cmd": 1.6, "spd": 0, "acc": 0}


# ---------------------------------------------------------------------- limp and stiff
def test_stiffening_holds_the_arm_where_it_is():
    """The servos remember their goals from before they went limp, so those have to be
    replaced first or the arm jumps back to them."""
    joints = {"b": 0.1, "s": 0.2, "e": 1.4, "t": 0.3, "r": 1.5, "g": 3.0}
    t = MockTransport(lambda c: {"T": 1051, **joints})
    RoArmM3(t).torque(True)
    goal, on = t.sent[-2], t.sent[-1]
    assert on == {"T": 210, "cmd": 1} and goal["T"] == 102 and goal["spd"] > 0
    assert [goal[k] for k in ("base", "shoulder", "elbow", "wrist", "roll", "hand")] == list(joints.values())


def test_going_limp_waits_for_the_arm_to_fold_up():
    replies = iter([0.0, None, None, 0.5, 0.9] + [1.2] * 50)

    def answer(cmd):
        if cmd["T"] == 105:
            s = next(replies)
            if s is None:
                raise TimeoutError
            return {"T": 1051, "s": s}
        return {}

    t = MockTransport(answer)
    drv = RoArmM3(t)
    drv.torque(False)
    assert t.sent[0] == {"T": 210, "cmd": 0}
    assert drv.feedback().joints[1] == 1.2  # it had stopped by the time I got control back

    arm = SimArm()
    arm.torque(False)
    assert arm.enc == REST
    arm.pose_by_hand(250.0, 20.0, -170.0, math.radians(80), math.pi / 2)
    fb = arm.feedback()
    assert fb.pitch == pytest.approx(math.radians(80), abs=0.02) and fb.joints[4] == pytest.approx(math.pi / 2)
    assert np.allclose(arm.true_tip(), [250.0, 20.0, -170.0], atol=0.1)
    arm.torque(True)
    with pytest.raises(ArmLimitError):
        arm.pose_by_hand(250.0, 20.0, -170.0, math.radians(80), math.pi / 2)


# ---------------------------------------------------------------------- pressing and sealing
def test_a_tilted_cup_presses_further_in():
    h = Heights.from_config(RigConfig.load())
    assert h.press(0.0) == 2.0
    assert h.press(math.radians(34)) == pytest.approx(5 * math.sin(math.radians(34)))
    assert h.press(math.radians(80)) <= h.travel


def test_every_spot_on_the_table_seals_after_a_touch_off():
    """The far corners are out of reach straight down, and one measured height has to do
    for the whole table. The cup has to seal on all of it, without being flattened."""
    rig = build_sim_rig(seed=1)
    geom, w = rig.geom, rig.world
    spots = [geom.pose(Slot(Place.POINT, p, k, Color.WHITE)) for p in range(1, 25) for k in (0, 2, 4)]
    w.squashed.clear()
    worst = 0.0
    for pose in spots:
        w.set_position([0] * 25, [0] * 25)
        w._drop_new(Color.WHITE, Slot(Place.POINT, 1, 0, Color.WHITE), 0.0).pos[:2] = pose.xy()
        rig.manip.pick(pose.xy(), geom.ct)
        assert w.held is not None, f"no seal at {np.round(pose.xy())}"
        worst = max(worst, abs(math.degrees(w.cup_tilt())))
        rig.manip.place(pose.xy(), geom.ct)
    assert 25 < worst < 40  # the corners really are tilted
    assert max(w.squashed, default=0.0) < 3.0


def test_the_sag_model_leaves_out_what_the_touch_already_has():
    cfg = RigConfig.load()
    rig = build_sim_rig(seed=0, cfg=cfg, calibrate_arm=False)
    h0 = rig.ctl.mount.shoulder_height
    h = touch_off(rig, (250.0, 0.0))
    assert h != h0
    from robotgammon.calibration.procedure import fit_gravity_from_feedback, gravity_points

    g = fit_gravity_from_feedback(rig.ctl, gravity_points(rig.geom), touch_xy=(250.0, 0.0))
    k = rig.ctl.kin
    assert abs(g.sag(k, 250.0, 0.0, -h, rig.ctl.preferred_pitch)) < 0.05
    assert abs(g.sag(k, 420.0, 100.0, -h, math.radians(70))) > 0.3  # but further out there's more


# ---------------------------------------------------------------------- did it come along?
def _executor(rig, seed=0, **kw):
    per = OraclePerception(rig.world, rig.geom, seed=seed)
    c = PickConfirmer(rig.geom, per.board, rig.manip.park, per.hidden)
    return Executor(rig.manip, lambda s, col: per.locate(s, col), verify_every=False, confirm=c, **kw), c


def test_the_camera_catches_empty_picks():
    rig = build_sim_rig(seed=0)
    rig.world.set_position(INITIAL_SIDE, INITIAL_SIDE)
    fails = iter([True, False, True, True, False])
    grip = rig.world._try_grip

    def leaky():
        if next(fails, False):
            return False
        return grip()

    rig.world._try_grip = leaky
    ex, c = _executor(rig)
    a = ex.run_one(Transfer(Color.WHITE, Slot(Place.POINT, 8, 2, Color.WHITE), Slot(Place.POINT, 5, 0, Color.WHITE), "move"))
    b = ex.run_one(Transfer(Color.WHITE, Slot(Place.POINT, 24, 1, Color.WHITE), Slot(Place.POINT, 4, 0, Color.WHITE), "move"))
    assert (a.attempts, b.attempts) == (2, 3) and c.stats["missed"] == 3
    for p in (5, 4):
        assert rig.world.slot_error(Slot(Place.POINT, p, 0, Color.WHITE), Color.WHITE) < 3.0


def test_giving_up_on_a_checker_says_so():
    rig = build_sim_rig(seed=0)
    rig.world.set_position(INITIAL_SIDE, INITIAL_SIDE)
    rig.world._try_grip = lambda: False
    ex, _ = _executor(rig)
    with pytest.raises(ManipulationError):
        ex.run_one(Transfer(Color.WHITE, Slot(Place.POINT, 8, 2, Color.WHITE), Slot(Place.POINT, 5, 0, Color.WHITE), "move"))


def test_reaching_for_a_checker_i_never_saw_doesnt_count_as_a_pick():
    """Nothing there afterwards either, so "it's gone" proves nothing. It has to turn up at
    the other end."""
    rig = build_sim_rig(seed=0)
    w = rig.world
    w.set_position(INITIAL_SIDE, INITIAL_SIDE)
    empty, dst = Slot(Place.BAR, 0, 0, Color.WHITE), Slot(Place.POINT, 20, 0, Color.WHITE)
    ex, c = _executor(rig)
    with pytest.raises(ManipulationError):
        ex.run_one(Transfer(Color.WHITE, empty, dst, "enter"))
    assert c.stats["missed"] == ex.max_attempts
    # The camera misses one that is there: I reach for its slot, and see it arrive.
    src = Slot(Place.POINT, 24, 1, Color.WHITE)
    per = OraclePerception(w, rig.geom)
    blind = Executor(rig.manip, lambda slot, color: None, verify_every=False,
                     confirm=PickConfirmer(rig.geom, per.board, rig.manip.park, per.hidden))
    assert blind.run_one(Transfer(Color.WHITE, src, dst, "move")).attempts == 1
    assert w.slot_error(dst, Color.WHITE) < 4.0


def test_a_stack_one_lower_than_the_record():
    """The game thinks there's a second layer and there isn't: two tries in thin air, and
    then one a checker's height down."""
    rig = build_sim_rig(seed=0)
    w = rig.world
    side = list(INITIAL_SIDE)
    w.set_position(side, INITIAL_SIDE)
    src = Slot(Place.POINT, 6, 5, Color.WHITE)  # would be on top of the first one
    assert rig.geom.pose(src).z > rig.geom.ct + 5
    dst = Slot(Place.POINT, 3, 0, Color.WHITE)
    ex, c = _executor(rig)
    res = ex.run_one(Transfer(Color.WHITE, src, dst, "move"))
    assert res.attempts == 3
    assert w.slot_error(dst, Color.WHITE) < 3.0


def test_a_die_left_behind_goes_again():
    """A die the cup never picked up still shows last turn's number. It mustn't count."""
    mgr, human, table, rig = make_sim_session(seed=1, rig=build_sim_rig(seed=1))
    w = rig.world
    w.set_dice([6, 6])
    grip, calls = w._try_grip, []

    def first_one_leaks():
        calls.append(1)
        return False if len(calls) == 1 else grip()

    w._try_grip = first_one_leaks
    assert mgr._throw([tuple(d.pos[:2]) for d in w.dice])
    assert sum(e.startswith("tumble") for e in w.events) == 2  # both of them, once each
    w._try_grip = lambda: False
    assert not mgr._throw([tuple(d.pos[:2]) for d in w.dice])  # it knows when it's beaten


def test_the_cube_gets_there_even_if_the_first_go_fails():
    mgr, human, table, rig = make_sim_session(seed=2, rig=build_sim_rig(seed=2))
    grip, calls = rig.world._try_grip, []

    def first_one_leaks():
        calls.append(1)
        return False if len(calls) == 1 else grip()

    rig.world._try_grip = first_one_leaks
    mgr._slide_cube("human")
    assert len(calls) == 2 and mgr.cube_where == "human"
    assert np.linalg.norm(rig.world.cube.pos[:2] - rig.geom.cube_pose("human").xy()) < 5.0


def test_a_whole_game_with_a_leaky_cup():
    """One grip in fourteen comes up empty for no reason, and nobody's told."""
    mgr, human, table, rig = make_sim_session(seed=4, rig=build_sim_rig(seed=4, p_miss=0.07))
    res = play_sim_match(mgr, human, table, length=1)
    assert "leak" in rig.world.events
    assert res.misreads == 0
    w, b, problems = rig.world.counts()
    assert (tuple(w), tuple(b)) == (mgr.game.white, mgr.game.black) and not problems["tilted"]


def test_manipulator_reads_its_heights_from_the_config():
    geom = BoardGeometry(RigConfig.load())
    m = Manipulator(ArmController.from_config(geom.cfg, SimArm()), connect_vacuum("sim", None), geom)
    assert (m.h.pick_press, m.h.place_clearance, m.h.travel, m.h.cup_radius) == (2.0, -2.0, 4.0, 5.0)
