"""The scripts for setting the hand and the camera up: suction_test, measure_tool, jog and
camera_check. A simulated arm stands in for mine, and a rendered table for the camera."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import needs_cv2

from robotgammon.arm.driver import RoArmM3
from robotgammon.arm.kinematics import ToolModel
from robotgammon.arm.sim import SimArm, SimArmParams
from robotgammon.arm.transport import MockTransport
from robotgammon.arm.vacuum import ArmSwitchVacuum, SimVacuum
from robotgammon.bench import link, measure, suction
from robotgammon.bench.jog import Jog, Refused
from robotgammon.bench.localfile import set_numbers
from robotgammon.rig.config import ConfigError, RigConfig, RigSetupError

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------- suction_test
class Wire(MockTransport):
    """An arm whose supply sags by `drop` volts with the lamp socket on."""

    def __init__(self, volts=12.0, drop=0.2, meter=True):
        super().__init__(self.answer)
        self.volts, self.drop, self.meter, self.led, self.on_line = volts, drop, meter, 0, None

    def send(self, cmd):
        super().send(cmd)
        if cmd.get("T") == 114:
            self.led = cmd["led"]

    def answer(self, cmd):
        v = self.volts - (self.drop if self.led else 0.0)
        return {"T": 1051, "x": 300, "y": 0, "z": 200, "tit": 0, "v": round(v * 100) if self.meter else 0}


def thirty(wire, n=30, sleep=lambda s: None, duty=255):
    drv = RoArmM3(wire)
    c = suction.cycles(drv, ArmSwitchVacuum(wire, duty), n, watching=suction.watch(drv), sleep=sleep)
    assert wire.led == 0  # whatever happened, it's off
    return c, suction.verdict(c, False, duty)


def test_a_socket_that_copes():
    c, says = thirty(Wire())
    assert c.ok and c.done == 30 and c.drop == pytest.approx(0.2, abs=0.02)
    assert says.startswith("VERDICT: the arm stayed up (lowest supply 11.8 V")


def test_a_supply_that_sags():
    c, says = thirty(Wire(drop=2.5))
    assert not c.ok and "struggling" in says and "2.5 V" in says and "--duty 200" in says
    assert "relay" in thirty(Wire(drop=2.5), duty=200)[1]


def test_a_restart_stops_the_test():
    wire = Wire()
    n = [0]

    def sleep(_):
        n[0] += 1
        if n[0] == 20:
            for line in ("ets Jul 29 2019 12:21:46", "rst:0x1 (POWERON_RESET)", "RoArm-M3 started"):
                wire.on_line(line)

    c, says = thirty(wire, sleep=sleep)
    assert c.restarts == 1 and c.done < 30 and "the arm restarted" in says


def test_an_arm_without_a_voltmeter(capsys):
    c, says = thirty(Wire(meter=False), n=3)
    assert c.ok and "doesn't report its supply" in says
    assert "the arm does not say" in capsys.readouterr().out


def test_suction_script_switches_off_and_says_so(monkeypatch, capsys):
    s, wire = script("suction_test"), Wire()
    monkeypatch.setattr(link, "connect_arm", lambda spec: (wire, RoArmM3(wire)))
    wire.led = 255  # something died with the pump on
    assert s.main(["off"]) == 0
    assert capsys.readouterr().out.splitlines() == ["arm supply with the pump off: 12.0 V", "off"]
    assert wire.led == 0
    monkeypatch.setattr("builtins.input", lambda *_: "")
    monkeypatch.setattr(suction.time, "sleep", lambda s: None)
    assert s.main(["on"]) == 0 and wire.led == 0
    assert {"T": 114, "led": 255} in wire.sent
    assert s.main(["pulse", "0.01", "--duty", "200"]) == 0 and {"T": 114, "led": 200} in wire.sent and wire.led == 0
    assert s.main(["cycles", "2"]) == 0
    assert s.main(["on", "--duty", "999"]) == 1


# ---------------------------------------------------------------------- measure_tool
def hand(down=194.8, radial=1.3, lateral=2.0, seed=0):
    p = SimArmParams(true_tool=ToolModel(down, radial), tool_roll=math.pi / 2, lateral=lateral)
    p.encoder_offset = dict.fromkeys(p.encoder_offset, 0.0)
    return SimArm(p)


def touch(slip: dict | None = None, roll=90.0, twists=True, tilts=True):
    """What the user does at each pose: put the cup on the dot about the way I asked."""
    rng, n = np.random.default_rng(2), [0]

    def prompt(drv, want):
        n[0] += 1
        dx = (slip or {}).get(n[0], 0.0)
        drv.pose_by_hand(250 + dx + rng.normal(0, 0.2), 10 + rng.normal(0, 0.2), -175 + rng.normal(0, 0.2),
                         math.radians((want.tilt if tilts else 90) + rng.normal(0, 3)),
                         math.radians(roll + (want.twist if twists else 0) + rng.normal(0, 3)))
    return prompt


def test_measuring_finds_the_cup_and_writes_it_down(tmp_path, capsys):
    s = script("measure_tool")
    f = tmp_path / "local.yaml"
    f.write_text("# mine\ntool:\n  compliance: 4.2  # flat minus touch\nheights:\n  pick_press: 2.1\n")
    arm = hand()
    assert s.run(arm, str(f), str(tmp_path / "calib"), ask=lambda p: "", prompt=touch()) == 0
    assert arm.torque_on
    out, cfg = capsys.readouterr().out, RigConfig.load(override=f)
    assert "tool.down = 19" in out and "the poses agree to" in out and "wrote tool.down and tool.radial into" in out
    assert "!" not in out
    t = cfg["tool"]
    assert t["down"] == pytest.approx(194.8, abs=1.0) and t["radial"] == pytest.approx(1.3, abs=1.0)
    assert t["roll_deg"] == pytest.approx(90 + math.degrees(math.atan2(2.0, 13.69 - 1.3)), abs=3)
    assert t["compliance"] == 4.2 and cfg["heights"]["pick_press"] == 2.1
    text = f.read_text()
    assert "# mine" in text and "# flat minus touch" in text and (tmp_path / "local.yaml.bak").exists()
    # And with those numbers the arm really does put its cup where I say.
    from robotgammon.rig.settings import check_settings
    assert not [w for w in check_settings(cfg, tmp_path / "calib").warnings if "measured" in w]
    tool, aside = arm.tool_at(math.radians(t["roll_deg"]))
    assert abs(aside) < 0.8 and tool.side == pytest.approx(t["radial"], abs=0.8)


@pytest.mark.parametrize("how,says", [
    ({"slip": {3: 9.0}}, "! "),
    ({"tilts": False}, "degrees between the most tilted"),
    ({"roll": 0.0}, "quarter turn"),
])
def test_a_bad_measurement_writes_nothing(tmp_path, capsys, how, says):
    f = tmp_path / "local.yaml"
    assert script("measure_tool").run(hand(), str(f), str(tmp_path), ask=lambda p: "", prompt=touch(**how)) == 1
    assert says in capsys.readouterr().out and not f.exists()


def test_giving_up_halfway_puts_the_motors_back_on(tmp_path):
    arm, asked = hand(), []

    def stop(drv, want):
        assert not drv.torque_on
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        script("measure_tool").run(arm, None, str(tmp_path), ask=lambda p: asked.append(p) or "", prompt=stop)
    assert arm.torque_on and "Hold the arm" in asked[-1]


def test_the_default_hand_measures_as_the_default_config():
    """The poses, the fit and the config have to mean the same thing by down and radial."""
    arm = SimArm(SimArmParams.ideal(ToolModel(190.0, 0.0)))
    arm.torque(False)
    f = measure.fit_tool(measure.touch_the_dot(arm, touch()))
    assert f.down == pytest.approx(190, abs=0.8) and f.radial == pytest.approx(0, abs=0.8) and f.roll == pytest.approx(90, abs=2)


@pytest.mark.parametrize("before", ["", "# only a comment\n", "tool:\n  down: 180 # old\n\n# next\nheights: {transit: 70}\n",
                                    "heights:\n    transit: 70\ntool:\n    cup_lean_deg: 12\n"])
def test_numbers_go_in_without_disturbing_the_rest(tmp_path, before):
    f = tmp_path / "local.yaml"
    f.write_text(before)
    old = yaml.safe_load(before) or {}
    set_numbers(f, {"tool.down": 194.8, "tool.radial": -1.2})
    new = yaml.safe_load(f.read_text())
    assert new["tool"] == {**old.get("tool", {}), "down": 194.8, "radial": -1.2}
    assert {k: v for k, v in new.items() if k != "tool"} == {k: v for k, v in old.items() if k != "tool"}
    assert all(c in f.read_text() for c in ("# only a comment", "# old", "# next") if c in before)


def test_a_file_i_cannot_edit_is_left_alone(tmp_path):
    f = tmp_path / "local.yaml"
    f.write_text("tool: {down: 180}\n")
    with pytest.raises(ConfigError, match="tool.down: 194.8"):
        set_numbers(f, {"tool.down": 194.8})
    assert f.read_text() == "tool: {down: 180}\n"


# ---------------------------------------------------------------------- jog
def jog(ask=None, **kw):
    cfg = RigConfig.load()
    arm = SimArm(SimArmParams.ideal(ToolModel(190.0, 0.0)))
    said = []
    j = Jog.make(cfg, arm, SimVacuum(False), ask=ask or (lambda p: ""), say=said.append, **kw)
    return j, arm, said


def test_jog_puts_the_cup_where_i_type():
    j, arm, _ = jog()
    assert arm.commands == 0  # nothing moves on its own
    j.do("go 250 0 -100 90")
    assert np.allclose(arm.true_tip(), [250, 0, -100], atol=0.5) and arm.true_pitch() == pytest.approx(math.pi / 2, abs=0.01)
    for line in ("x+40", "y - 60", "z-28"):
        j.do(line)
    assert np.allclose(arm.true_tip(), [290, -60, -128], atol=0.5)
    j.do("go 380 0 -130 70")
    assert np.allclose(arm.true_tip(), [380, 0, -130], atol=0.5) and math.degrees(arm.true_pitch()) == pytest.approx(70, abs=0.5)
    j.do("pitch 80")
    assert np.allclose(arm.true_tip(), [380, 0, -130], atol=0.5) and math.degrees(arm.true_pitch()) == pytest.approx(80, abs=0.5)


def test_jog_turns_the_wrist_before_it_goes_anywhere():
    j, arm, _ = jog()
    start, seen = arm.true_tip()[2], []
    move = arm.move_to

    def spy(*a, **k):
        move(*a, **k)
        seen.append((arm.true_tip()[2], math.degrees(arm.roll)))

    arm.move_to = spy
    j.do("go 250 0 -100 90")
    assert all(roll > 89 for z, roll in seen if z < start - 10)
    assert max(abs(b[1] - a[1]) for a, b in zip(seen, seen[1:])) < 6  # no whip


@pytest.mark.parametrize("line,says", [
    ("x+90", "at most"), ("go 900 0 0", "any tilt"), ("go 430 224 -125 90", "but I can at"),
    ("jaw 5", "1.08"), ("go 1 2", "like this"), ("dance", "don't know"), ("speed 900", "between"),
])
def test_jog_says_no_with_a_reason(line, says):
    j, arm, _ = jog()
    j.do("go 250 0 -100 90")
    n = arm.commands
    with pytest.raises(Refused, match=says):
        j.do(line)
    assert arm.commands == n


def test_jog_suggests_a_tilt_that_works():
    j, arm, _ = jog()
    j.do("go 250 0 -100 90")
    with pytest.raises(Refused) as e:
        j.do("go 430 224 -125 90")
    j.do(str(e.value).split(": ")[-1])
    assert np.allclose(arm.true_tip(), [430, 224, -125], atol=0.5)


def test_feel_goes_down_half_a_millimetre_at_a_time():
    keys = iter(["", "", "", "u", "s"])
    j, arm, said = jog(ask=lambda p: next(keys))
    j.ctl.sync()
    j.do("go 250 0 -100 90")
    j.do("feel")
    assert arm.true_tip()[2] == pytest.approx(-101.0, abs=0.1) and said[-1].endswith("-101.0")


def test_jog_stops_when_something_is_in_the_way():
    """The tip can't go below -170 (a board that's higher than I thought)."""
    j, arm, _ = jog()
    j.do("go 250 0 -120 90")
    settle = arm._settle

    def floor(q):
        if arm.kin.fk(**q)[2] + (171.67 - 190.0) > -170:
            settle(q)

    arm._settle = floor
    with pytest.raises(Refused, match="in the way"):
        j.do("z-80")
    assert arm.true_tip()[2] > -171


def test_jog_limp_and_stiff():
    j, arm, said = jog()
    j.do("limp")
    assert not arm.torque_on
    with pytest.raises(Refused, match="stiff"):
        j.do("x+5")
    arm.pose_by_hand(250, 0, -80, math.pi / 2, 0.3)
    j.do("stiff")
    assert arm.torque_on and np.allclose(j.ctl.current[2], -80, atol=0.5)
    j.do("go 250 0 -100 90")
    assert np.allclose(arm.true_tip(), [250, 0, -100], atol=0.5)


def test_jog_from_the_rest_pose_goes_home_first():
    j, arm, _ = jog()
    j.do("limp")
    j.do("stiff")  # still folded up
    with pytest.raises(Refused, match="home"):
        j.do("go 250 0 -100 90")
    j.do("home")
    j.do("go 250 0 -100 90")
    assert np.allclose(arm.true_tip(), [250, 0, -100], atol=0.5)


def test_jog_script_switches_the_suction_off_on_the_way_out(monkeypatch, capsys):
    s, vac = script("jog"), SimVacuum(False)
    monkeypatch.setattr(vac, "close", vac.release)
    arm = SimArm(SimArmParams.ideal(ToolModel(190.0, 0.0)))
    arm.close = lambda: None
    monkeypatch.setattr(s, "connect", lambda *a, **k: (arm, vac))
    lines = iter(["jaw 1.6", "g", "what", "q"])
    monkeypatch.setattr("builtins.input", lambda p="": next(lines))
    assert s.main(["--gripper", "2.9"]) == 0
    assert vac.events == ["grip", "release"] and not vac.on and arm.commands == 0 and arm.gripper == 1.6
    assert "don't know" in capsys.readouterr().out


def test_no_arm_is_a_sentence_and_not_a_traceback(monkeypatch, capsys):
    def nothing(spec):
        raise RigSetupError("I can't open the arm's port")

    monkeypatch.setattr(link, "connect_arm", nothing)
    for name, args in (("jog", []), ("measure_tool", []), ("suction_test", ["off"])):
        assert script(name).main(args) == 1
        assert "can't open the arm's port" in capsys.readouterr().out


# ---------------------------------------------------------------------- camera_check
@pytest.fixture(scope="module")
def table():
    """A picture of the empty table from wherever I hang the camera."""
    pytest.importorskip("cv2")
    from robotgammon.calibration.camera import Intrinsics, look_at
    from robotgammon.perception.render import Renderer
    from robotgammon.sim.rig import build_sim_rig

    rig = build_sim_rig(seed=0, calibrate_arm=False)
    rig.ctl.park()
    rig.world.set_position([0] * 25, [0] * 25)

    def shot(eye=(302, 78, 750), aim=None, size=(1296, 972), hfov=79.0, markers=None):
        intr = Intrinsics.guess(*size, hfov)
        intr.dist = np.array([-0.05, 0.01, 0, 0, 0])
        cam = look_at(intr, np.array(eye, float), np.array([*(aim or eye[:2]), 0.0]))
        m = rig.cfg.raw["fiducials"]["markers"]
        keep = dict(m)
        m.update(markers or {})
        try:
            return Renderer(rig.geom, cam).render(rig.world.snapshot(), rng=np.random.default_rng(0))
        finally:
            m.update(keep)
    return shot


def seen(img, hfov=79.0):
    from robotgammon.bench import aim
    from robotgammon.calibration.camera import Intrinsics

    return aim.look(img, RigConfig.load(), Intrinsics.guess(img.shape[1], img.shape[0], hfov))


@needs_cv2
def test_a_well_placed_camera(table):
    o = seen(table())
    assert o.ok and o.markers == [0, 1, 2, 3]
    assert o.lines()[-1] == "ALL GOOD: fix the camera exactly where it is."
    assert o.height == pytest.approx(750, abs=30) and o.tilt < 3
    assert "in view: board and markers, dice tray, robot's bear-off tray, your bear-off area" in o.lines()


@needs_cv2
def test_a_phone_from_higher_up(table):
    assert seen(table((302, 78, 1020), size=(1280, 720), hfov=65), 65).ok


@needs_cv2
@pytest.mark.parametrize("eye,says", [
    ((302, 78, 540), "raise it"),
    ((80, 60, 700), "towards the bear-off tray end"),
    ((302, 330, 700), "towards the arm"),
])
def test_which_way_to_move_the_camera(table, eye, says):
    o = seen(table(eye))
    assert not o.ok and says in " ".join(o.advice), o.lines()


@needs_cv2
def test_following_the_advice_gets_there(table):
    """Moves come out in board millimetres, so taking them literally has to work."""
    import re

    eye = np.array([120.0, -20.0, 640.0])
    for _ in range(4):
        o = seen(table(tuple(eye)))
        if o.ok:
            return
        text = " ".join(o.advice)
        for mm, way in re.findall(r"(\d+) mm (away from the arm|towards the arm|towards the bear-off tray end|towards the dice tower end)", text):
            eye += {"away from the arm": [0, 1, 0], "towards the arm": [0, -1, 0], "towards the bear-off tray end": [1, 0, 0],
                    "towards the dice tower end": [-1, 0, 0]}[way] * np.array(float(mm))
        up = re.search(r"raise it by about (\d+)%", text)
        eye[2] *= 1 + float(up.group(1)) / 100 if up else 1
    raise AssertionError(o.lines())


@needs_cv2
def test_a_camera_looking_from_the_side(table):
    assert "level the camera" in " ".join(seen(table((302, -200, 700), (302, 120))).advice)


@needs_cv2
def test_a_stretched_picture(table):
    import cv2

    img = cv2.resize(table((302, 78, 950), size=(1600, 900)), (1600, 1200))
    assert "stretched" in " ".join(seen(img).problems)


@needs_cv2
def test_markers_stuck_down_wrong(table):
    swapped = seen(table(markers={1: [509.0, 405.0], 2: [509.0, -25.0]}))
    assert swapped.problems == ["markers 1 and 2 are in each other's place"]
    moved = seen(table(markers={3: [0.0, 395.0]}))
    assert "marker 3 is 2" in moved.problems[0] and "towards the dice tower end" in moved.problems[0]
    assert not swapped.ok and not moved.ok


@needs_cv2
def test_a_marker_turned_round(table):
    from robotgammon.calibration.camera import aruco_detector, detect_markers

    img = table()
    c = detect_markers(img, aruco_detector())[2]
    x, y = (c.min(0) - 5).astype(int)
    n = int(np.ptp(c, axis=0).max()) + 10
    img[y:y + n, x:x + n] = np.rot90(img[y:y + n, x:x + n]).copy()
    assert seen(img).problems[0].startswith("marker 2 is turned round")


@needs_cv2
def test_camera_check_says_when_the_light_is_wrong(table):
    img = table().astype(float)
    assert seen(img.clip(0, 255).astype(np.uint8)).ok
    bright, dim = seen((img * 1.5).clip(0, 255).astype(np.uint8)), seen((img * 0.5).astype(np.uint8))
    assert not bright.ok and bright.problems[0].startswith("it's too bright")
    assert not dim.ok and dim.problems[0].startswith("it's too dark") and "(it's -6;" in dim.problems[0]


@needs_cv2
def test_camera_check_on_a_photo(table, tmp_path, capsys):
    import cv2

    s = script("camera_check")
    cv2.imwrite(str(tmp_path / "a.png"), table())
    args = ["--image", str(tmp_path / "a.png"), "--calib", str(tmp_path), "--out", str(tmp_path / "out.jpg")]
    assert s.main(args) == 0
    out = capsys.readouterr().out
    assert out.startswith("picture: 1296 x 972, lens guessed from the spec\nmarkers: 4 of 4 (ids 0 1 2 3)\n")
    assert (tmp_path / "out.jpg").exists()
    assert s.main(["--image", str(tmp_path / "nope.png")]) == 1


@needs_cv2
def test_camera_check_live_and_list(table, tmp_path, monkeypatch, capsys):
    s, img = script("camera_check"), table()

    class Cap:
        def read(self):
            return True, img.copy()

        def grab(self):
            return True

        def release(self):
            pass

    def opened(device, size, **kw):
        if device not in (1, "1"):
            raise s.CameraError("no")
        return Cap()

    monkeypatch.setattr(s, "open_camera", opened)
    monkeypatch.chdir(tmp_path)
    assert s.main(["--list"]) == 0
    assert "camera 1: 1296 x 972 -> cam1.jpg" in capsys.readouterr().out and (tmp_path / "cam1.jpg").exists()
    assert s.main(["--device", "1", "--size", "1296x972"]) == 0
    assert "ALL GOOD" in capsys.readouterr().out
    assert s.main(["--device", "1", "--size", "2592x1944"]) == 1  # it ignored the size I asked for
    assert "[1296, 972]" in capsys.readouterr().out
