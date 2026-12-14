import math

import numpy as np
import pytest

from robotgammon.arm.kinematics import FIRMWARE_TOOL, ArmKinematics, ToolModel
from robotgammon.core import Color
from robotgammon.rig.config import RigConfig
from robotgammon.rig.frames import MountTransform
from robotgammon.rig.geometry import BoardGeometry


@pytest.fixture(scope="module")
def geo():
    return BoardGeometry(RigConfig.load())


def test_field_size(geo):
    assert geo.width == pytest.approx(484.0)
    assert geo.depth == pytest.approx(380.0)


def test_point_layout(geo):
    # Robot (White) home on the near right, point 1 in the right corner, 6 next to the bar.
    assert geo.point_x(1) > geo.point_x(6) > geo.bar_x
    assert geo.point_x(7) < geo.bar_x and geo.point_x(12) < geo.point_x(7)
    assert geo.point_is_near(1) and geo.point_is_near(12)
    assert not geo.point_is_near(13) and not geo.point_is_near(24)
    # 12 and 13 face each other across the board, as do 1 and 24.
    assert geo.point_x(12) == pytest.approx(geo.point_x(13))
    assert geo.point_x(1) == pytest.approx(geo.point_x(24))
    xs = sorted(geo.point_x(p) for p in range(1, 13))
    assert np.allclose(np.diff(xs)[np.diff(xs) < 40], 37.0)


def test_slots_stack_after_five(geo):
    a = geo.point_slot(6, 0)
    b = geo.point_slot(6, 5)
    assert (a.x, a.y) == pytest.approx((b.x, b.y))
    assert b.z == pytest.approx(2 * geo.ct)
    far = geo.point_slot(19, 0)
    assert far.y > geo.depth / 2


def test_locate_roundtrip(geo):
    for p in range(1, 25):
        for k in range(5):
            s = geo.point_slot(p, k)
            assert geo.locate(s.x, s.y) == ("point", p)
    for c in (Color.WHITE, Color.BLACK):
        s = geo.bar_slot(c, 1)
        assert geo.locate(s.x, s.y) == ("bar", c)
    s = geo.off_slot(4)
    assert geo.locate(s.x, s.y) == ("off", None)


def test_mirrored_home(tmp_path):
    cfg = RigConfig.load()
    cfg.raw["board"]["robot_home"] = "left"
    geo = BoardGeometry(cfg)
    assert geo.point_x(1) < geo.bar_x


def test_fk_ik_roundtrip():
    kin = ArmKinematics()
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, y = rng.uniform(100, 450), rng.uniform(-250, 250)
        z = rng.uniform(-200, 50)
        pitch = rng.uniform(0.3, 1.6)
        j = kin.ik(x, y, z, pitch)
        if j is None:
            continue
        fx, fy, fz, fp = kin.fk(j["base"], j["shoulder"], j["elbow"], j["wrist"])
        assert (fx, fy, fz, fp) == pytest.approx((x, y, z, pitch), abs=1e-6)


def test_home_pose_matches_firmware_description():
    kin = ArmKinematics()
    x, y, z, pitch = kin.fk(0.0, 0.0, math.pi / 2, 0.0)
    # Upper arm vertical, forearm and gripper horizontal: tip well forward, near shoulder height + 236.
    assert x > 300 and abs(y) < 1e-9
    assert pitch == pytest.approx(0.0)


def test_firmware_target_moves_virtual_tip_to_same_wrist():
    tool = ToolModel(along=186.0, side=13.69)
    kin = ArmKinematics(tool)
    target = (300.0, 50.0, -150.0)
    pitch = math.pi / 2
    fw = kin.firmware_target(*target, pitch)
    j_fw = ArmKinematics(FIRMWARE_TOOL).ik(*fw, pitch)
    j_tool = kin.ik(*target, pitch)
    for k in ("base", "shoulder", "elbow", "wrist"):
        assert j_fw[k] == pytest.approx(j_tool[k], abs=1e-9)
    assert kin.tool_from_firmware(*fw, pitch) == pytest.approx(target)


def test_whole_board_reachable_with_tilt(geo):
    cfg = RigConfig.load()
    mount = MountTransform.from_config(cfg)
    t = cfg["tool"]
    kin = ArmKinematics(ToolModel(t["down"], t["radial"]))
    tilted = 0
    for p in range(1, 25):
        for k in (0, 4):
            s = geo.point_slot(p, k)
            a = mount.board_to_arm(s.xyz())
            pitch = kin.choose_pitch(*a, minimum=math.radians(t["min_pitch_deg"]))
            assert pitch is not None, (p, k)
            tilted += pitch < math.pi / 2 - 1e-6
    assert tilted > 0  # the far row needs a tilted tool, as expected


def test_mount_transform_roundtrip():
    mount = MountTransform.from_config(RigConfig.load())
    p = np.array([100.0, 200.0, 11.0])
    assert mount.arm_to_board(mount.board_to_arm(p)) == pytest.approx(p)
    # Firmware +x points along board +y.
    d = mount.arm_to_board([100.0, 0.0, 0.0]) - mount.arm_to_board([0.0, 0.0, 0.0])
    assert d[:2] == pytest.approx([0.0, 100.0], abs=1e-9)
