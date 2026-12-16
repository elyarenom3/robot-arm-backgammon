"""Everything the game manager needs from the overhead camera, behind one object."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calibration.camera import BoardCamera
from ..core.position import Color
from ..rig.geometry import BoardGeometry, Slot
from .board_state import BoardStateEstimator, ConfusionModel, Observation
from .cube import CubeReader, CubeReading
from .detect import CheckerDetector, Detection
from .dice import DiceReader, DiceReading
from .hands import HandWatcher


@dataclass
class BoardView:
    detections: list[Detection]
    observation: Observation


class Perception:
    def __init__(self, geom: BoardGeometry, cam: BoardCamera, confusion: ConfusionModel | None = None,
                 use_cnn: bool = True, hand_dilation: float | None = None):
        self.geom = geom
        self.cam = cam
        self.detector = CheckerDetector(geom, cam)
        self.dice_reader = DiceReader(geom, cam)
        self.dice_cnn = None
        if use_cnn:
            from .learned import DiceCNNReader

            self.dice_cnn = DiceCNNReader.load(self.dice_reader)
        self.cube_reader = CubeReader(geom, cam)
        dil = hand_dilation if hand_dilation is not None else float(geom.cfg.get("safety.hand_dilation", 100.0))
        self.hands = HandWatcher(cam, dilation=dil)
        self.estimator = BoardStateEstimator(geom, confusion)
        self.last_view: BoardView | None = None

    def board(self, img: np.ndarray) -> BoardView:
        dets = self.detector.detect(img)
        view = BoardView(dets, Observation.from_detections(dets, self.geom))
        self.last_view = view
        return view

    def dice(self, img: np.ndarray) -> DiceReading:
        return (self.dice_cnn or self.dice_reader).read(img)

    def cube(self, img: np.ndarray) -> CubeReading | None:
        return self.cube_reader.read(img)

    def locate(self, slot: Slot, color: Color, view: BoardView | None = None) -> np.ndarray | None:
        """Where the checker that belongs in `slot` really is (board xy at its own top
        height), from the latest board view."""
        view = view or self.last_view
        if view is None:
            return None
        pose = self.geom.pose(slot)
        best, best_d = None, self.geom.cd * 0.8
        for d in view.detections:
            if d.color is not color:
                continue
            dist = float(np.hypot(d.x - pose.x, d.y - pose.y))
            if dist < best_d:
                best, best_d = d, dist
        if best is None:
            return None
        if abs(pose.z - self.geom.ct) < 0.5:
            return np.array([best.x, best.y])
        # Detections are measured on the plane of a first-layer checker's top; a checker
        # higher up the stack sits on a different plane, so re-intersect its ray.
        px = self.cam.project(np.array([[best.x, best.y, self.geom.ct]]))
        return self.cam.pixel_to_board(px, pose.z)[0][:2]

    def hidden(self, xy, z: float = 0.0) -> bool:
        """Is the arm in front of a checker-sized spot in the picture right now? When I
        don't know where the arm is, I say yes."""
        mask = self.hands.arm_mask() if self.hands.arm_mask is not None else None
        if mask is None:
            return True
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        ring = np.column_stack([xy[0] + self.geom.cd / 2 * np.cos(a), xy[1] + self.geom.cd / 2 * np.sin(a),
                                np.full(12, z)])
        px = np.round(self.cam.project(np.vstack([ring, [xy[0], xy[1], z]]))).astype(int)
        h, w = mask.shape[:2]
        inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        return bool((mask[px[inside, 1], px[inside, 0]] > 0).any())
