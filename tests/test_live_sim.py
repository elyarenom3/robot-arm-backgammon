"""The commands I type at the real rig, run whole, with the simulated arm and table behind
them and a rendered camera on top."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from robotgammon.cli import main
from robotgammon.core.position import Color
from robotgammon.rig.geometry import Place, Slot

pytest.importorskip("cv2")


def one_checker(world, sloppiness=0.0):
    """An empty table but for one of the robot's checkers on its bar."""
    world.checkers = []
    return world._drop_new(Color.WHITE, Slot(Place.BAR, 0, 0, Color.WHITE), sloppiness)


class FakeRig:
    """Stands in for the USB devices: one simulated table behind all three of them."""

    def __init__(self, monkeypatch, tmp_path, seed=0, p_miss=0.0):
        from robotgammon.perception.render import Renderer
        from robotgammon.sim.rig import build_sim_rig, touch_off

        self.sim = build_sim_rig(seed=seed, calibrate_arm=False, p_miss=p_miss)
        self.world, self.geom = self.sim.world, self.sim.geom
        self.renderer = Renderer(self.geom)
        self.rng = np.random.default_rng(seed)
        self.calib = tmp_path / "calib"
        self.renderer.cam.intr.save(self.calib / "intrinsics.json")
        # The one thing I do by hand first: the touch height, into configs/local.yaml.
        self.local = tmp_path / "local.yaml"
        self.local.write_text(f"arm_mount:\n  shoulder_height: {touch_off(self.sim):.2f}\n")
        fake = self

        class Camera:
            def __init__(self, *a, **k):
                pass

            def capture(self):
                return fake.renderer.render(fake.world.snapshot(), rng=fake.rng)

            latest = capture
            last_age = 0.0

        monkeypatch.setattr("robotgammon.manager.table.CameraTable", Camera)
        monkeypatch.setattr("robotgammon.rig.live.connect_arm", lambda spec, cfg=None: (None, self.sim.arm))
        monkeypatch.setattr("robotgammon.rig.live.connect_vacuum", lambda spec, t, cfg=None: self.world.vacuum)
        # The arm's clock is simulated, so there's nothing to be gained by moving slowly.
        monkeypatch.setattr("robotgammon.arm.controller.MotionLimits", self._fast)

    @staticmethod
    def _fast(**kw):
        from robotgammon.arm.motion import MotionLimits

        return MotionLimits(v_max=400, a_max=4000, v_descend=100)

    def args(self, cmd, *more):
        return ["rig", cmd, "--arm", "sim", "--config", str(self.local), "--calib", str(self.calib), *more]

    def put_puck(self, *_):
        """What the person does when asked: one checker on my bar, roughly."""
        one_checker(self.world, 2.0)
        return ""


@pytest.mark.slow
def test_rig_arm_then_rig_check(monkeypatch, tmp_path, capsys):
    fake = FakeRig(monkeypatch, tmp_path, seed=4, p_miss=0.03)
    monkeypatch.setattr("builtins.input", fake.put_puck)
    assert main(fake.args("arm", "--spacing", "100", "--extra", "4")) == 0
    out = capsys.readouterr().out
    assert "sags up to" in out and "fitted on" in out
    worst = float(out.split("worst ")[-1].split(" mm")[0])
    assert worst < 3.0
    for f in ("arm_model.json", "gravity.json", "calibrated_with.json", "arm_run.npz"):
        assert (fake.calib / f).exists()
    assert not fake.world.vacuum.on

    assert main(fake.args("check", "--points", "5")) == 0
    assert "(fine)" in capsys.readouterr().out

    # Measuring the cup again makes that calibration out of date, and it says so.
    fake.local.write_text(fake.local.read_text() + "tool:\n  down: 187.0\n")
    main(["rig", "settings", "--config", str(fake.local), "--calib", str(fake.calib)])
    assert "tool.down changed since I calibrated the arm" in capsys.readouterr().out


def test_rig_arm_says_what_is_wrong(monkeypatch, tmp_path, capsys):
    fake = FakeRig(monkeypatch, tmp_path)
    # No checker where I asked for one.
    monkeypatch.setattr("builtins.input", lambda *_: fake.world.checkers.clear())
    assert main(fake.args("arm")) == 1
    assert "can't see a white checker near" in capsys.readouterr().out
    # A cup that never grips.
    monkeypatch.setattr("builtins.input", fake.put_puck)
    fake.world._try_grip = lambda: False
    assert main(fake.args("arm", "--no-gravity")) == 1
    assert "still at (242," in capsys.readouterr().out
    assert not (fake.calib / "arm_model.json").exists()  # nothing half done left behind
    # Probing without anything to probe with.
    assert main(fake.args("arm", "--probe")) == 1
    assert "pressure sensor" in capsys.readouterr().out
    # A touch height with its minus sign.
    fake.local.write_text("arm_mount:\n  shoulder_height: -176.0\n")
    moves = fake.sim.arm.commands
    assert main(fake.args("arm")) == 1
    assert "without its minus sign" in capsys.readouterr().out and fake.sim.arm.commands == moves
    # A box I forgot to fill in.
    fake.local.write_text("tool:\n  down: FILL_IN\n")
    assert main(fake.args("check")) == 1
    assert "tool.down should be a number" in capsys.readouterr().out


def test_calibration_keeps_the_checker_off_the_cube(monkeypatch, tmp_path):
    """Put down against the cube it leans on it, and the cup can't get it back."""
    from robotgammon.perception.pipeline import Perception
    from robotgammon.rig import commands

    fake = FakeRig(monkeypatch, tmp_path)
    fake.sim.ctl.park()
    g, cam = fake.geom, fake.renderer.cam
    rig = SimpleNamespace(geom=g, manip=fake.sim.manip, perception=Perception(g, cam, use_cnn=False),
                          table=SimpleNamespace(capture=lambda: fake.renderer.render(fake.world.snapshot(), rng=fake.rng)))
    x0, y0, x1, y1 = g.field_bounds()
    for at in ((242.0, 190.0), (242.0, 340.0), (130.0, 200.0)):  # in the middle, on the human's side, just left somewhere
        fake.world.cube.pos[:2] = at
        cube = commands._where_is_the_cube(rig)
        assert np.hypot(*(cube - at)) < 4.0
        for pts in (commands._puck_grid(rig, 70.0, cube), commands._random_spots(rig, 500, cube)):
            # Clear of it by a centimetre, whichever way round it lies.
            assert np.hypot(*(pts[:, :2] - at).T).min() > g.cd / 2 + 25.0 / np.sqrt(2) + 5.0
            on_board = pts[pts[:, 1] > 0]
            r = g.cd / 2 + 5.0  # and clear of the rim
            assert (on_board[:, 0] > x0 + r).all() and (on_board[:, 0] < x1 - r).all()
            assert (on_board[:, 1] > y0 + r).all() and (on_board[:, 1] < y1 - r).all()
        assert len(commands._puck_grid(rig, 70.0, cube)) == len(commands._puck_grid(rig, 70.0, np.array([-900.0, -900.0])))
    rig.perception.cube = lambda img: None  # one without a marker on it, say
    assert tuple(commands._where_is_the_cube(rig)) == (242.0, 190.0)


def test_the_puck_tells_empty_from_slipped():
    from robotgammon.calibration.puck import Puck, PuckLost
    from robotgammon.sim.rig import build_sim_rig
    from robotgammon.sim.session import OraclePerception

    rig = build_sim_rig(seed=0)
    w, g = rig.world, rig.geom
    per = OraclePerception(w, g, seed=0)
    one_checker(w)
    start = g.pose(Slot(Place.BAR, 0, 0, Color.WHITE)).xy()
    said = []
    puck = Puck(g, rig.manip, lambda: per.board().detections, start, say=said.append)
    puck.find()
    assert puck.others() == []
    w._drop_new(Color.BLACK, Slot(Place.POINT, 3, 0, Color.BLACK), 0.0)
    assert len(puck.others()) == 1
    w.checkers.pop()
    grip, missed = w._try_grip, iter([True, False])
    w._try_grip = lambda: False if next(missed, False) else grip()
    goal = np.array([150.0, 200.0, 9.0])
    at = puck(goal)
    assert np.linalg.norm(at - goal[:2]) < 3 and puck.stats["empty"] == 1
    assert np.linalg.norm(puck.picked_at - start) < 2
    # Dropped half way: not a measurement, but I know where to go next.
    place = rig.manip.place

    def drop_early(xy, z):
        place([300.0, 250.0], z)

    rig.manip.place = drop_early
    assert puck([60.0, 100.0, 9.0]) is None and puck.stats["slipped"] == 1 and "slipped" in said[-1]
    rig.manip.place = place
    assert puck(goal) is not None and np.linalg.norm(puck.picked_at - [300, 250]) < 3
    # Not seen: neither that placement nor the next one counts.
    look, puck.look = puck.look, lambda: []
    assert puck([300.0, 100.0, 9.0]) is None
    puck.look = look
    assert puck(goal) is None and puck([100.0, 100.0, 9.0]) is not None
    w._try_grip = lambda: False
    with pytest.raises(PuckLost):
        puck(goal)


def test_a_carried_checker_gives_the_base_away():
    """The cup's errors come out of where a carried checker lands, shift of the base and
    all, up to the one part that can't show (a cup that's off centre the same way all over)."""
    from robotgammon.calibration.carry import CarriedFit

    rng = np.random.default_rng(0)
    base, shift, yaw = np.array([242.0, -70.0]), np.array([3.0, -2.0]), 0.008

    def e(q):  # what's wrong with this arm
        d = q - base
        r = np.linalg.norm(d, axis=1, keepdims=True)
        return shift + yaw * np.column_stack([-d[:, 1], d[:, 0]]) + d / r * (0.5 + 1.5 * np.sin(r / 120.0))

    def turn(a):
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    at = [np.array([242.0, 100.0])]
    c = np.column_stack([rng.uniform(20, 470, 45), rng.uniform(20, 360, 45)])
    ang = lambda q: np.arctan2(q[1] - base[1], q[0] - base[0])  # noqa: E731
    for goal in c:
        p = at[-1]
        at.append(goal + e(goal[None])[0] - turn(ang(goal) - ang(p)) @ e(p[None])[0] + rng.normal(0, 0.2, 2))
    f = CarriedFit(c, np.array(at[:-1]), np.array(at[1:]), base)
    assert np.linalg.norm(f.shift - shift) < 0.7
    q = np.column_stack([rng.uniform(40, 450, 30), rng.uniform(40, 340, 30)])
    off = e(q) - f.error(q)
    # What's left turns with the arm and is the same at every reach.
    d = (q - base) / np.linalg.norm(q - base, axis=1, keepdims=True)
    out, side = (off * d).sum(1), off[:, 1] * d[:, 0] - off[:, 0] * d[:, 1]
    assert out.std() < 0.4 and side.std() < 0.4
