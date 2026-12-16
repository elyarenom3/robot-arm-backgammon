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


def test_arm_seen_behind_its_commands_is_not_a_hand():
    """Frames show the arm a little behind my last command (camera latency, and the arm
    trailing its setpoints). Masking only the commanded pose, the arm found itself in
    its own way, held, and since it then never moved the mask never caught up: the
    ROS game sat there until the interlock gave up. The mask has to cover where the
    arm has been lately, and after a hold, where it actually stopped."""
    pytest.importorskip("cv2")
    from robotgammon.perception.hands import HandWatcher
    from robotgammon.perception.render import Renderer
    from robotgammon.rig.live import arm_mask, watch_for_hands
    from robotgammon.sim.rig import build_sim_rig

    sim = build_sim_rig(seed=0, calibrate_arm=False)
    renderer = Renderer(sim.geom)
    rng = np.random.default_rng(0)
    ctl = sim.ctl
    ctl.park()
    hands = HandWatcher(renderer.cam)
    hands.set_background(renderer.render(sim.world.snapshot(), rng=rng))

    a = np.array([120.0, 200.0, 40.0])
    ctl.move_to(a)
    frame = renderer.render(sim.world.snapshot(), rng=rng)  # the camera still shows the arm here...
    ctl.line(a + [150.0, 0.0, 0.0])                         # ...while it has been told to go on
    ahead = np.array([[270.0, 200.0], [100.0, 120.0]])      # and next it turns back

    w, h = renderer.cam.intr.size
    only_last = arm_mask(renderer.cam, (h, w), ctl.current[:3], ctl.mount.base_xy, ctl.mount.shoulder_height)
    assert not hands.path_clear(ahead, hands.regions(frame, only_last))  # the old mask: stuck

    watch_for_hands(ctl, hands, renderer.cam, lambda: frame)
    assert ctl.is_clear(ahead)

    # After a hold the arm is wherever it got to (here: back at a, short of my last
    # command), and that's what the trail ends on. This arm is uncalibrated, so where
    # it says it is is a few mm off.
    commanded = ctl.current[:3].copy()
    sim.arm.move_to(*ctl.firmware_command(a, ctl.pitch_for(a)), ctl.pitch_for(a))
    ctl._hold()
    stopped = ctl.recent_positions(0.5)[-1]
    assert np.linalg.norm(stopped - a) < 15.0 and np.linalg.norm(stopped - commanded) > 100.0


def test_a_blocked_arm_asks_before_giving_up():
    from robotgammon.arm.controller import SafetyPause
    from robotgammon.sim.rig import build_sim_rig

    sim = build_sim_rig(seed=0, calibrate_arm=False)
    ctl = sim.ctl
    ctl.park()
    ctl.pause_timeout = 0.5
    state = {"clear": False, "asked": 0}
    ctl.is_clear = lambda path: state["clear"]

    def asked() -> bool:
        state["asked"] += 1
        state["clear"] = True  # they moved whatever it was
        return True

    ctl.on_blocked = asked
    goal = np.array([150.0, 200.0, 40.0])
    ctl.move_to(goal)
    assert state["asked"] == 1
    assert np.linalg.norm(sim.world.tip() - goal) < 5.0

    state["clear"] = False
    ctl.on_blocked = lambda: False  # they said no
    with pytest.raises(SafetyPause):
        ctl.move_to(np.array([300.0, 200.0, 40.0]))
    ctl.on_blocked = None  # nobody to ask
    with pytest.raises(SafetyPause):
        ctl.move_to(np.array([300.0, 200.0, 40.0]))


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
    grid = calibration_grid(geom, 70.0, z=z, include_fixtures=False)
    grid = grid[rng.permutation(len(grid))]
    model, run = calibrate(rig.ctl, observe, grid, candidates=calibration_grid(geom, 55.0, z=z, include_fixtures=False),
                           extra=6, geom=geom)
    assert len(run.commanded) >= len(grid) - 1

    raw = np.linalg.norm(np.array(run.observed) - np.array(run.commanded)[:, :2], axis=1)
    check = np.array([[150.0, 90.0, z], [330.0, 300.0, z], [420.0, 140.0, z], [80.0, 330.0, z]])
    v = verify(rig.ctl, model, observe, check, tol=2.0)
    assert len(v.errors) >= 3
    assert np.median(v.errors) < np.median(raw)
    assert np.median(v.errors) < 1.5
    print(f"raw median {np.median(raw):.2f} mm, corrected median {np.median(v.errors):.2f} mm, worst {v.worst:.2f}")


def test_a_reference_taken_over_the_tray_does_not_leave_a_ghost():
    """After rolling, the arm hovers over the dice tray while the dice are read, and
    that's when the hand watcher took its reference for the move. Once the arm moved
    off, the patch it had covered no longer matched and looked like a hand: the ROS
    game held five times in one game like that."""
    pytest.importorskip("cv2")
    from robotgammon.perception.hands import HandWatcher
    from robotgammon.perception.render import Renderer
    from robotgammon.rig.live import arm_mask, watch_for_hands
    from robotgammon.sim.rig import build_sim_rig

    sim = build_sim_rig(seed=0, calibrate_arm=False)
    renderer = Renderer(sim.geom)
    rng = np.random.default_rng(0)
    ctl = sim.ctl
    ctl.park()
    x0, y0, x1, y1 = sim.geom.dice_tray()
    over_tray = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 120.0])
    far = np.array([300.0, 250.0, 60.0])
    w, h = renderer.cam.intr.size

    def ghost(keep_old_under_arm: bool) -> bool:
        hands = HandWatcher(renderer.cam)
        ctl.park()
        hands.set_background(renderer.render(sim.world.snapshot(), rng=rng))  # the human's turn, arm parked
        if keep_old_under_arm:
            watch_for_hands(ctl, hands, renderer.cam, lambda: None)
            ctl.is_clear = None  # only the arm mask is under test here, not the interlock
        ctl.move_to(over_tray)
        hands.set_background(renderer.render(sim.world.snapshot(), rng=rng))  # the arm over the tray
        ctl.move_to(far)
        mask = arm_mask(renderer.cam, (h, w), ctl.recent_positions(0.5), ctl.mount.base_xy, ctl.mount.shoulder_height)
        regions = hands.regions(renderer.render(sim.world.snapshot(), rng=rng), mask)
        return any(np.linalg.norm(r.mean(axis=0) - over_tray[:2]) < 120.0 for r in regions)

    assert ghost(keep_old_under_arm=False)  # the old behaviour: a "hand" where the arm had been
    assert not ghost(keep_old_under_arm=True)
