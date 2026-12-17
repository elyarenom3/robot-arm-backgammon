import json
import math

import numpy as np
import pytest

from robotgammon.arm.controller import ArmController, SafetyPause, Unreachable
from robotgammon.arm.driver import RoArmM3
from robotgammon.arm.gains import Gains, apply_gains
from robotgammon.arm.gravity import GravityModel
from robotgammon.arm.kinematics import ArmKinematics, ToolModel
from robotgammon.arm.motion import MotionLimits, segment, trapezoid_profile
from robotgammon.arm.protocol import Feedback, cmd_pid, cmd_xyzt, encode
from robotgammon.arm.sim import SimArm, SimArmParams
from robotgammon.arm.transport import MockTransport, SerialTransport, answers
from robotgammon.arm.vacuum import SimVacuum
from robotgammon.rig.config import RigConfig
from robotgammon.rig.frames import MountTransform


def test_protocol_encoding():
    line = encode(cmd_xyzt(100.123, -5, 30, math.pi / 2))
    msg = json.loads(line)
    assert line.endswith(b"\n")
    assert msg["T"] == 1041 and msg["x"] == 100.12 and msg["t"] == round(math.pi / 2, 4)
    assert cmd_xyzt(1, 2, 3, 0, spd=0.25)["T"] == 104
    assert cmd_pid(2, 32) == {"T": 108, "joint": 2, "p": 32, "i": 0}


def test_feedback_parse():
    fb = Feedback.parse({"T": 1051, "x": 300.5, "y": -1.2, "z": 40, "tit": 1.57, "b": 0.1, "s": 0.2,
                         "e": 1.5, "t": 0.3, "r": 0, "g": 3.14, "tB": 12, "tS": -80, "tE": 40,
                         "tT": 3, "tR": 0, "tG": 0, "v": 1205})
    assert fb.x == 300.5 and fb.pitch == 1.57 and fb.joints[2] == 1.5
    assert fb.load["shoulder"] == -80 and abs(fb.voltage - 12.05) < 1e-9


def test_driver_sends_immediate_targets():
    t = MockTransport(lambda cmd: {"T": 1051, "x": 1, "y": 2, "z": 3, "tit": 1.5})
    arm = RoArmM3(t, rate_hz=1000)
    arm.move_to(200, 10, -50, math.pi / 2)
    assert t.sent[-1]["T"] == 1041 and t.sent[-1]["z"] == -50
    assert arm.feedback().y == 2


def test_opening_the_port_does_not_restart_the_arm(monkeypatch):
    """RTS up with DTR down is the ESP32's reset, and the system raises both on opening."""
    posix = pytest.importorskip("serial.serialposix")
    pty = pytest.importorskip("pty")
    import os

    lines = {"dtr": True, "rts": True}
    seen = []

    def drive(name):
        def update(self):
            lines[name] = getattr(self, f"_{name}_state")
            seen.append(dict(lines))
        return update

    monkeypatch.setattr(posix.Serial, "_update_dtr_state", drive("dtr"))
    monkeypatch.setattr(posix.Serial, "_update_rts_state", drive("rts"))
    ours, theirs = pty.openpty()
    try:
        SerialTransport(os.ttyname(theirs)).close()
    finally:
        os.close(ours)
        os.close(theirs)
    assert seen and not any(s["rts"] and not s["dtr"] for s in seen)
    assert lines == {"dtr": False, "rts": False}


def test_an_arm_that_is_starting_up_gets_longer_to_answer():
    def after(n):
        def respond(cmd):
            if len(t.sent) <= n:
                raise TimeoutError
            return {"T": 1051}
        return respond

    t = MockTransport(after(6))
    assert not answers(t) and len(t.sent) == 3  # nothing there: the other socket
    t = MockTransport(after(6))
    t.heard = True
    assert answers(t) and len(t.sent) == 7
    t = MockTransport(after(10**9))
    t.heard = True
    assert not answers(t, startup=0.05)  # talks, but it's no arm


def test_trapezoid_profile():
    lim = MotionLimits(v_max=150, a_max=400, rate_hz=30)
    for d in (0.5, 10, 100, 400):
        s = trapezoid_profile(d, lim.v_max, lim.a_max, lim.rate_hz)
        assert s[-1] == 1.0 and np.all(np.diff(s) >= -1e-12)
        steps = np.diff(np.concatenate([[0], s])) * d
        assert steps.max() <= lim.v_max / lim.rate_hz + 1e-6
    pts = segment(np.array([0, 0, 0, 1.0]), np.array([100, 0, 0, 1.5]), lim)
    assert np.allclose(pts[-1], [100, 0, 0, 1.5])


def test_gains_ramp_and_cap():
    t = MockTransport()
    arm = RoArmM3(t, rate_hz=1000)
    apply_gains(arm, Gains({"shoulder": 32}))
    assert [c["p"] for c in t.sent] == [32]
    with pytest.raises(ValueError):
        apply_gains(arm, Gains({"elbow": 80}))
    t.sent.clear()
    apply_gains(arm, Gains({"elbow": 64}), allow_high=True)
    assert [c["p"] for c in t.sent] == [32, 48, 64]
    assert all(c["i"] == 0 for c in t.sent)


def test_gravity_fit_recovers_synthetic_sag():
    kin = ArmKinematics(ToolModel(186.0, 13.69))
    true = GravityModel(np.array([0.4, 0.3, 0.2, 0.5]))
    rng = np.random.default_rng(0)
    cmds, meas = [], []
    while len(cmds) < 60:
        x, y, z = rng.uniform(150, 380), rng.uniform(-200, 200), rng.uniform(-170, -120)
        if not kin.reachable(x, y, z, math.pi / 2):
            continue
        cmds.append((x, y, z, math.pi / 2))
        meas.append(z - true.sag(kin, x, y, z, math.pi / 2) + rng.normal(0, 0.05))
    fit = GravityModel.fit(kin, np.array(cmds), np.array(meas))
    errs = [abs(fit.sag(kin, *c) - true.sag(kin, *c)) for c in cmds]
    assert max(errs) < 0.15


def _controller(sim: SimArm, **kw) -> ArmController:
    cfg = RigConfig.load()
    ctl = ArmController.from_config(cfg, sim, **kw)
    ctl.limits = MotionLimits(v_max=400, a_max=4000, v_descend=100, rate_hz=30)
    return ctl


def _true_board(sim: SimArm, ctl: ArmController) -> np.ndarray:
    return ctl.mount.arm_to_board(sim.true_tip())


def test_ideal_sim_hits_targets_exactly():
    cfg = RigConfig.load()
    tool = ToolModel(float(cfg["tool"]["down"]), float(cfg["tool"]["radial"]))
    sim = SimArm(SimArmParams.ideal(tool))
    ctl = _controller(sim)
    for target in ([100, 50, 5], [400, 300, 5], [242, 200, 20], [30, 350, 8]):
        ctl.move_to(np.array(target, float))
        assert np.allclose(_true_board(sim, ctl), target, atol=0.05), target


def test_consistent_approach_beats_direct_moves():
    """Friction bands: same-direction approach gives tight scatter, random directions don't."""
    target = np.array([150.0, 120.0, 5.0])
    starts = [np.array(p, float) for p in ([40, 30, 60], [420, 350, 60], [300, 20, 60], [60, 340, 60],
                                          [450, 100, 60], [100, 250, 60])] * 3

    def spread(consistent: bool) -> float:
        sim = SimArm(SimArmParams(seed=3, scatter=0.0001))
        ctl = _controller(sim)
        landed = []
        for s in starts:
            ctl.move_to(s, descend=False)
            ctl.line(s, adapt=True)
            if consistent:
                ctl.move_to(target)
            else:
                ctl.line(target)
            landed.append(_true_board(sim, ctl)[:2])
        landed = np.array(landed)
        return float(np.linalg.norm(landed - landed.mean(0), axis=1).max())

    tight, loose = spread(True), spread(False)
    assert tight < 0.6
    assert loose > 2 * tight


def test_higher_gains_reduce_error():
    target = np.array([242.0, 300.0, 5.0])

    def error(p: int) -> float:
        sim = SimArm(SimArmParams(seed=1, scatter=0.0))
        sim.p.encoder_offset = dict.fromkeys(sim.p.encoder_offset, 0.0)
        cfg = RigConfig.load()
        sim.p.true_tool = ToolModel(float(cfg["tool"]["down"]), float(cfg["tool"]["radial"]))
        for j in ("base", "shoulder", "elbow", "wrist"):
            sim.gains[j] = p
        ctl = _controller(sim)
        ctl.move_to(target)
        return float(np.linalg.norm(_true_board(sim, ctl) - target))

    e16, e32, e64 = error(16), error(32), error(64)
    assert e32 < 0.75 * e16 and e64 < 0.6 * e32


def test_sim_tip_lands_low_from_sag():
    sim = SimArm(SimArmParams(seed=0, scatter=0.0, encoder_offset=dict.fromkeys(("base", "shoulder", "elbow", "wrist"), 0.0)))
    cfg = RigConfig.load()
    sim.p.true_tool = ToolModel(float(cfg["tool"]["down"]), float(cfg["tool"]["radial"]))
    ctl = _controller(sim)
    ctl.move_to(np.array([242.0, 250.0, 5.0]))
    z = _true_board(sim, ctl)[2]
    assert 0.5 < 5.0 - z < 8.0


def test_unreachable_and_safety_pause():
    sim = SimArm()
    ctl = _controller(sim)
    with pytest.raises(Unreachable):
        ctl.move_to(np.array([1500.0, 900.0, 5.0]))
    blocked = {"n": 0}

    def clear(path):
        blocked["n"] += 1
        return blocked["n"] > 3

    ctl2 = _controller(SimArm(), is_clear=clear)
    ctl2.move_to(np.array([200.0, 100.0, 30.0]), descend=False)
    assert any(e[0] == "pause" for e in ctl2.log)
    ctl3 = _controller(SimArm(), is_clear=lambda path: False, pause_timeout=0.3)
    with pytest.raises(SafetyPause):
        ctl3.move_to(np.array([200.0, 100.0, 30.0]))


def test_park_and_mount_roundtrip():
    cfg = RigConfig.load()
    m = MountTransform.from_config(cfg)
    p = np.array([123.0, 45.0, 6.0])
    assert np.allclose(m.arm_to_board(m.board_to_arm(p)), p)
    ctl = _controller(SimArm())
    ctl.park()
    assert np.allclose(ctl.current[:3], ctl.park_point)


def test_sim_vacuum_states():
    v = SimVacuum()
    v.grip()
    assert v.holding() is False
    v.sealed = True
    assert v.holding() is True
    v.release()
    assert v.holding() is False and v.events == ["grip", "release"]
