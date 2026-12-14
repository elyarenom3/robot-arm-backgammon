"""Board frame <-> arm firmware frame.

The nominal transform comes from where I clamped the arm (rig.yaml: arm_mount). The
calibration in robotgammon.calibration replaces it with a fitted one plus a residual
correction field; both expose the same `board_to_arm` / `arm_to_board` methods.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import RigConfig


@dataclass
class MountTransform:
    base_xy: np.ndarray  # arm base axis in the board frame
    shoulder_height: float  # shoulder pivot above the board surface
    yaw: float  # angle of firmware +x in the board frame (rad)

    @staticmethod
    def from_config(cfg: RigConfig) -> MountTransform:
        m = cfg["arm_mount"]
        return MountTransform(np.array(m["base_xy"], float), float(m["shoulder_height"]), math.radians(m["yaw_deg"]))

    def _rot(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def arm_to_board(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        xy = self._rot() @ p[:2] + self.base_xy
        return np.array([xy[0], xy[1], p[2] + self.shoulder_height])

    def board_to_arm(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        xy = self._rot().T @ (p[:2] - self.base_xy)
        return np.array([xy[0], xy[1], p[2] - self.shoulder_height])

    def as_matrix(self) -> np.ndarray:
        """4x4 homogeneous arm->board transform."""
        t = np.eye(4)
        t[:2, :2] = self._rot()
        t[:2, 3] = self.base_xy
        t[2, 3] = self.shoulder_height
        return t
