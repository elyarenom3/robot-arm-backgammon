"""The ROS-free helpers: these run with plain pytest, no ROS install needed."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from robotgammon_ros.convert import (
    MM,
    array_to_image_fields,
    camera_info_fields,
    camera_info_yaml,
    camera_transform,
    checker_markers,
    image_to_array,
    intrinsics_from_camera_info,
    matrix_from_quat,
    mount_transform,
    quat_from_matrix,
)

URDF = Path(__file__).resolve().parents[1] / "urdf" / "roarm_m3.urdf"


def _random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_quaternions_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = _random_rotation(rng)
        assert np.allclose(matrix_from_quat(quat_from_matrix(r)), r, atol=1e-9)


def test_images_round_trip():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (7, 11, 3), dtype=np.uint8)
    f = array_to_image_fields(img)
    assert np.array_equal(image_to_array(f["height"], f["width"], "bgr8", f["step"], f["data"]), img)
    rgb = img[:, :, ::-1].tobytes()
    assert np.array_equal(image_to_array(7, 11, "rgb8", 33, rgb), img)
    padded = np.zeros((7, 40), np.uint8)
    padded[:, :33] = img.reshape(7, 33)
    assert np.array_equal(image_to_array(7, 11, "bgr8", 40, padded.tobytes()), img)


def test_camera_info_round_trip_and_yaml():
    yaml = pytest.importorskip("yaml")
    from robotgammon.calibration.camera import Intrinsics

    intr = Intrinsics(np.array([[900.0, 0, 640], [0, 905, 360], [0, 0, 1]]), np.array([0.1, -0.05, 0.001, 0.0, 0.01]),
                      (1280, 720), 0.3)
    f = camera_info_fields(intr)
    back = intrinsics_from_camera_info(f["k"], f["d"], f["width"], f["height"])
    assert np.allclose(back.k, intr.k) and np.allclose(back.dist, intr.dist) and back.size == (1280, 720)
    assert intrinsics_from_camera_info([0.0] * 9, [], 640, 480) is None
    y = yaml.safe_load(camera_info_yaml(intr))
    assert y["image_width"] == 1280 and np.allclose(np.reshape(y["camera_matrix"]["data"], (3, 3)), intr.k)


def test_camera_transform_puts_the_camera_where_it_is():
    pytest.importorskip("cv2")
    from robotgammon.perception.render import default_camera

    cam = default_camera()
    t, q = camera_transform(cam)
    assert np.allclose(np.array(t) * MM, cam.center_board(), atol=1e-6)
    # A board point seen from the camera frame: R_board_cam^T (p - c) must equal R p + t.
    p = np.array([120.0, 300.0, 5.0])
    r_bc = matrix_from_quat(q)
    in_cam = r_bc.T @ (p - np.array(t) * MM)
    assert np.allclose(in_cam, cam.r @ p + np.asarray(cam.tvec).reshape(3), atol=1e-6)


def test_mount_transform_matches_the_config():
    from robotgammon.rig.config import RigConfig
    from robotgammon.rig.frames import MountTransform

    m = MountTransform.from_config(RigConfig.load())
    t, q = mount_transform(m)
    p_arm = np.array([100.0, 20.0, -50.0])
    via_tf = matrix_from_quat(q) @ (p_arm / MM) + np.array(t)
    assert np.allclose(via_tf * MM, m.arm_to_board(p_arm), atol=1e-6)


def _urdf_fk(joints: dict[str, float]) -> np.ndarray:
    """Tool tip in roarm_base for these joint angles, by walking the URDF."""
    root = ET.parse(URDF).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], "tool_tip"
    while link in by_child:
        j = by_child[link]
        chain.append(j)
        link = j.find("parent").get("link")
    tf = np.eye(4)
    for j in reversed(chain):
        o = j.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz").split()]) if o is not None else np.zeros(3)
        step = np.eye(4)
        step[:3, 3] = xyz
        tf = tf @ step
        if j.get("type") == "revolute":
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            axis /= np.linalg.norm(axis)
            a = joints.get(j.get("name"), 0.0)
            k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            rot = np.eye(4)
            rot[:3, :3] = np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k
            tf = tf @ rot
    return tf[:3, 3] * MM


def test_urdf_agrees_with_the_firmware_kinematics():
    from robotgammon.arm.kinematics import ArmKinematics

    kin = ArmKinematics()
    rng = np.random.default_rng(2)
    for _ in range(50):
        b, s, e, w, r = rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(0.1, 2.5), rng.uniform(-1.2, 1.2), rng.uniform(-3, 3)
        x, y, z, _pitch = kin.fk(b, s, e, w)
        got = _urdf_fk({"base_joint": b, "shoulder_joint": s, "elbow_joint": e, "wrist_joint": w, "roll_joint": r})
        assert np.allclose(got, [x, y, z], atol=1e-3), (got, (x, y, z))


def test_checker_markers_for_the_opening_position():
    from robotgammon.core.position import INITIAL_SIDE
    from robotgammon.rig.config import RigConfig
    from robotgammon.rig.geometry import BoardGeometry

    geom = BoardGeometry(RigConfig.load())
    ms = checker_markers(geom, INITIAL_SIDE, INITIAL_SIDE)
    assert len(ms) == 30 and {m["color"] for m in ms} == {"white", "black"}
    assert all(0 < m["xyz"][2] < 0.05 for m in ms)
    xy = np.array([m["xyz"][:2] for m in ms])
    assert min(np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1:]) > 0.9 * geom.cd / MM
