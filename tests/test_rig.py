"""The real-rig layer, exercised on the simulator: device specs, the arm mask, the
pause switch, and the puck calibration seen through rendered camera frames."""

from __future__ import annotations

import numpy as np
import pytest

from robotgammon.core.position import Color


def test_device_specs():
    from robotgammon.arm.sim import SimArm
    from robotgammon.arm.vacuum import SimVacuum
    from robotgammon.rig.live import RigSetupError, connect_arm, connect_vacuum

    t, drv = connect_arm("sim")
    assert t is None and isinstance(drv, SimArm)
    assert isinstance(connect_vacuum("sim", None), SimVacuum)
    with pytest.raises(RigSetupError):
        connect_vacuum("arm", None)  # the arm's own switch needs a real arm
    with pytest.raises(RigSetupError):
        connect_arm("bluetooth:nope")


def test_arm_mask_covers_the_arm_and_nothing_else():
    pytest.importorskip("cv2")
    from robotgammon.perception.render import default_camera

    cam = default_camera()
    w, h = cam.intr.size
    from robotgammon.rig.live import arm_mask

    tip = np.array([300.0, 150.0, 20.0])
    mask = arm_mask(cam, (h, w), tip, base_xy=(242.0, -70.0), shoulder_h=120.0)
    u, v = cam.project(np.array([tip]))[0].astype(int)
    assert mask[v, u] == 255
    u, v = cam.project(np.array([[40.0, 380.0, 0.0]]))[0].astype(int)  # far corner of the board
    assert mask[v, u] == 0
    assert 0.01 < (mask > 0).mean() < 0.25


def test_pause_is_immediate_and_holds_the_arm():
    from robotgammon.manager.interaction import HumanEvent, QueueInteraction
    from robotgammon.sim.rig import build_sim_rig

    io = QueueInteraction()
    io.push(HumanEvent("pause"))
    assert io.paused and io.poll() is None  # not queued behind anything
    io.push(HumanEvent("resume"))
    assert not io.paused

    rig = build_sim_rig(seed=0, calibrate_arm=False)
    rig.ctl.park()
    calls = {"n": 0}

    def paused():
        calls["n"] += 1
        return 2 <= calls["n"] <= 6  # pressed mid-move, released a moment later

    rig.ctl.paused = paused
    target = np.array([350.0, 120.0, 30.0])
    rig.ctl.move_to(target)
    assert any(e[0] == "user pause" for e in rig.ctl.log)
    assert np.linalg.norm(rig.world.tip()[:2] - target[:2]) < 6.0  # and it finished the move afterwards


def test_rig_park_with_simulated_devices(tmp_path):
    from robotgammon.cli import main

    assert main(["rig", "park", "--arm", "sim", "--vacuum", "sim", "--calib", str(tmp_path)]) == 0


def test_rig_play_refuses_without_calibration(tmp_path, capsys):
    from robotgammon.cli import main

    assert main(["rig", "play", "--arm", "sim", "--vacuum", "sim", "--calib", str(tmp_path), "--tts", "none"]) == 1
    assert "rig camera" in capsys.readouterr().out


@pytest.mark.slow
def test_puck_calibration_through_the_camera():
    """The real calibration path end to end: the arm carries a checker around, the
    camera (rendered here) says where it landed, and the fitted model has to beat the
    raw arm."""
    pytest.importorskip("cv2")
    from robotgammon.calibration.procedure import calibrate, calibration_grid, verify
    from robotgammon.perception.render import Renderer
    from robotgammon.rig.geometry import Place, Slot
    from robotgammon.rig.live import LiveRig, attach_camera, calibration_z, puck_observer
    from robotgammon.sim.rig import build_sim_rig

    sim = build_sim_rig(seed=4, calibrate_arm=False)
    geom = sim.geom
    renderer = Renderer(geom)
    rng = np.random.default_rng(0)

    class RenderTable:
        def capture(self):
            return renderer.render(sim.world.snapshot(), rng=rng)

    white = [0] * 24 + [1]  # one robot checker, on its bar
    sim.world.set_position(white, [0] * 25)
    rig = LiveRig(sim.cfg, geom, None, sim.arm, sim.world.vacuum, sim.ctl, sim.manip, RenderTable(), renderer.cam.intr)
    attach_camera(rig, use_cnn=False, watch_hands=False)
    assert rig.cam.markers_used == 4

    start = geom.pose(Slot(Place.BAR, 0, 0, Color.WHITE)).xy()
    observe = puck_observer(rig, start)
    z = calibration_z(geom, rig.manip)
    grid = calibration_grid(geom, 110.0, z=z, include_fixtures=False)
    model, run = calibrate(rig.ctl, observe, grid, candidates=calibration_grid(geom, 55.0, z=z, include_fixtures=False),
                           extra=3)
    assert len(run.commanded) >= len(grid) - 1

    raw = np.linalg.norm(np.array(run.observed) - np.array(run.commanded)[:, :2], axis=1)
    check = np.array([[150.0, 90.0, z], [330.0, 300.0, z], [420.0, 140.0, z], [80.0, 330.0, z]])
    v = verify(rig.ctl, model, observe, check, tol=2.0)
    assert len(v.errors) >= 3
    assert np.median(v.errors) < np.median(raw)
    assert np.median(v.errors) < 1.5
    print(f"raw median {np.median(raw):.2f} mm, corrected median {np.median(v.errors):.2f} mm, worst {v.worst:.2f}")
