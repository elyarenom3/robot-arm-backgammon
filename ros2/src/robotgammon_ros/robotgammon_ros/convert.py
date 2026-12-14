"""Conversions between the robotgammon core and ROS conventions, with no ROS imports
so they can be tested anywhere.

The core works in millimetres in the board frame (x along the board, y away from the
robot, z up, origin at the robot-side left corner of the playing field). ROS wants
metres (REP 103). Frames I publish:

    board                 root, the board frame itself
    roarm_base            the arm's firmware frame: base axis at shoulder height
    camera_optical        the overhead camera (z out of the lens, x right, y down)
"""

from __future__ import annotations

import math

import numpy as np

MM = 1000.0
JOINT_NAMES = ("base_joint", "shoulder_joint", "elbow_joint", "wrist_joint", "roll_joint", "gripper_joint")


def to_m(v):
    return np.asarray(v, float) / MM


def to_mm(v):
    return np.asarray(v, float) * MM


# ---------------------------------------------------------------------- rotations
def quat_from_matrix(r: np.ndarray) -> tuple[float, float, float, float]:
    """(x, y, z, w) for a proper rotation matrix."""
    r = np.asarray(r, float)
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


def quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def matrix_from_quat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


# ---------------------------------------------------------------------- transforms
def mount_transform(mount) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """board -> roarm_base from a MountTransform: where the arm's firmware frame sits."""
    t = (float(mount.base_xy[0]) / MM, float(mount.base_xy[1]) / MM, float(mount.shoulder_height) / MM)
    return t, quat_from_yaw(float(mount.yaw))


def camera_transform(cam) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """board -> camera_optical from a BoardCamera (x_cam = R x_board + t)."""
    r = cam.r
    centre = -r.T @ np.asarray(cam.tvec, float).reshape(3)
    return tuple(float(v) / MM for v in centre), quat_from_matrix(r.T)


# ---------------------------------------------------------------------- images
def image_to_array(height: int, width: int, encoding: str, step: int, data) -> np.ndarray:
    """A sensor_msgs/Image's fields as a BGR uint8 array (copied)."""
    buf = np.frombuffer(bytes(data), np.uint8)
    enc = encoding.lower()
    if enc in ("bgr8", "rgb8"):
        img = buf.reshape(height, step)[:, : width * 3].reshape(height, width, 3)
        return img[:, :, ::-1].copy() if enc == "rgb8" else img.copy()
    if enc in ("mono8", "8uc1"):
        g = buf.reshape(height, step)[:, :width]
        return np.repeat(g[:, :, None], 3, axis=2)
    if enc in ("bgra8", "rgba8"):
        img = buf.reshape(height, step)[:, : width * 4].reshape(height, width, 4)[:, :, :3]
        return img[:, :, ::-1].copy() if enc == "rgba8" else img.copy()
    if enc in ("yuv422_yuy2", "yuyv"):
        import cv2

        return cv2.cvtColor(buf.reshape(height, step)[:, : width * 2].reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUYV)
    raise ValueError(f"I don't handle {encoding!r} images; ask the camera driver for bgr8 or rgb8")


def array_to_image_fields(img: np.ndarray) -> dict:
    img = np.ascontiguousarray(img, np.uint8)
    h, w = img.shape[:2]
    return {"height": h, "width": w, "encoding": "bgr8", "is_bigendian": 0, "step": w * 3, "data": img.tobytes()}


# ---------------------------------------------------------------------- camera calibration
def intrinsics_from_camera_info(k, d, width: int, height: int):
    from robotgammon.calibration.camera import Intrinsics

    k = np.asarray(k, float).reshape(3, 3)
    if not np.any(k):
        return None  # an uncalibrated camera driver publishes zeros
    return Intrinsics(k, np.asarray(d, float).reshape(-1), (int(width), int(height)), float("nan"))


def camera_info_fields(intr) -> dict:
    """sensor_msgs/CameraInfo fields for my Intrinsics (plumb_bob, no rectification)."""
    k = np.asarray(intr.k, float)
    d = list(np.asarray(intr.dist, float).reshape(-1))
    d = (d + [0.0] * 5)[: max(5, len(d))]
    p = np.zeros((3, 4))
    p[:, :3] = k
    return {"width": int(intr.size[0]), "height": int(intr.size[1]), "distortion_model": "plumb_bob",
            "d": d, "k": list(k.reshape(-1)), "r": [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0], "p": list(p.reshape(-1))}


def camera_info_yaml(intr, name: str = "overhead") -> str:
    """The camera_calibration YAML format that camera drivers' camera_info_url reads."""
    f = camera_info_fields(intr)

    def mat(rows, cols, data):
        vals = ", ".join(f"{v:.8g}" for v in data)
        return f"\n  rows: {rows}\n  cols: {cols}\n  data: [{vals}]"

    return (f"image_width: {f['width']}\nimage_height: {f['height']}\ncamera_name: {name}\n"
            f"camera_matrix:{mat(3, 3, f['k'])}\ndistortion_model: plumb_bob\n"
            f"distortion_coefficients:{mat(1, len(f['d']), f['d'])}\n"
            f"rectification_matrix:{mat(3, 3, f['r'])}\nprojection_matrix:{mat(3, 4, f['p'])}\n")


# ---------------------------------------------------------------------- what to draw in RViz
def checker_markers(geom, white, black) -> list[dict]:
    """Where every checker sits for a position, the way the planner stacks them:
    dicts with colour name and centre (m, board frame)."""
    from robotgammon.core.position import Color
    from robotgammon.manip.planner import _Heights, side_locations

    heights = _Heights([0] * 25, [0] * 25)
    heights.h.clear()
    out = []
    for color, side in ((Color.WHITE, white), (Color.BLACK, black)):
        for loc, n in side_locations(tuple(side), color).items():
            for _ in range(n):
                pose = geom.pose(heights.put(loc, color))
                out.append({"color": color.name.lower(),
                            "xyz": (pose.x / MM, pose.y / MM, (pose.z - geom.ct / 2) / MM)})
    return out


def jsonable(o):
    """json.dumps default= for numpy values and enums inside event payloads."""
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "name"):
        return o.name.lower()
    return str(o)
