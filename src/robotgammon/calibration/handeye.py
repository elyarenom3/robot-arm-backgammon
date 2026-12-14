"""Hand-eye calibration for the optional wrist camera (eye-in-hand).

The overhead camera does all the real work; the wrist camera is for close-up checks
(is that checker really seated?) and for the dice skill. For it I need the camera's
pose in the tool frame, which is the classic AX = XB problem: move the arm to a dozen
poses looking at a fixed ChArUco board, record the tool pose (from kinematics) and the
board pose in the camera (from solvePnP), and let OpenCV solve it.
"""

from __future__ import annotations

import math

import numpy as np

from ..arm.kinematics import ArmKinematics


def tool_pose(kin: ArmKinematics, joints: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation of the tool frame in the arm frame.

    Tool frame: z along the tool (out of the cup), x in the arm's vertical plane."""
    x, y, z, pitch = kin.fk(joints["base"], joints["shoulder"], joints["elbow"], joints["wrist"])
    b = joints["base"]
    roll = joints.get("roll", 0.0)
    radial = np.array([math.cos(b), math.sin(b), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    tz = math.cos(pitch) * radial - math.sin(pitch) * up
    tx = math.sin(pitch) * radial + math.cos(pitch) * up
    ty = np.cross(tz, tx)
    r = np.stack([tx, ty, tz], 1)
    cr, sr = math.cos(roll), math.sin(roll)
    r = r @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return r, np.array([x, y, z])


def solve_hand_eye(tool_rs, tool_ts, target_rs, target_ts, method: str = "PARK"):
    """Camera pose in the tool frame from paired observations."""
    import cv2

    flag = getattr(cv2, f"CALIB_HAND_EYE_{method}")
    r, t = cv2.calibrateHandEye(tool_rs, tool_ts, target_rs, target_ts, method=flag)
    return r, t.ravel()
