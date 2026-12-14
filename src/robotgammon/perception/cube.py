"""The doubling cube: an ArUco marker on every face says which value is up.

Face ids are 20..25 for 64 (the centred cube), 2, 4, 8, 16, 32. Where the cube sits
(centre, robot's side, human's side) says who owns it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calibration.camera import BoardCamera, aruco_detector, detect_markers
from ..rig.geometry import BoardGeometry
from .render import CUBE_MARKER_BASE, CUBE_VALUES


@dataclass
class CubeReading:
    value: int  # 1 = centred (64 face up)
    where: str  # "centre", "robot", "human" or "unknown"
    xy: tuple[float, float]


class CubeReader:
    def __init__(self, geom: BoardGeometry, cam: BoardCamera, dictionary: str = "DICT_4X4_50"):
        self.geom = geom
        self.cam = cam
        self.det = aruco_detector(dictionary)
        self.size = float(geom.fixtures["cube_size"])

    def read(self, img: np.ndarray) -> CubeReading | None:
        found = detect_markers(img, self.det)
        for mid, corners in found.items():
            k = mid - CUBE_MARKER_BASE
            if 0 <= k < len(CUBE_VALUES):
                xy = self.cam.pixel_to_board(corners.mean(0)[None], self.size)[0][:2]
                where, best = "unknown", 1e9
                for name in ("centre", "robot", "human"):
                    d = float(np.linalg.norm(self.geom.cube_pose(name).xy() - xy))
                    if d < best:
                        where, best = name, d
                if best > 60:
                    where = "unknown"
                return CubeReading(CUBE_VALUES[k], where, (float(xy[0]), float(xy[1])))
        return None
