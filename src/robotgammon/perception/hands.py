"""Is anyone's hand in the way?

During the robot's turn nothing on the table should change except what the arm does.
I keep a background frame from the moment the arm started, and anything that differs
from it by a lot, outside the arm's own footprint, counts as an intrusion. A hand
within `dilation` mm of the arm's planned path pauses the arm (ArmController.is_clear).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..calibration.camera import BoardCamera

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class HandWatcher:
    def __init__(self, cam: BoardCamera, dilation: float = 100.0, hand_height: float = 60.0,
                 thresh: float = 40.0, min_area_px: int = 1500, scale: float = 0.5):
        self.cam = cam
        self.dilation = dilation
        self.hand_height = hand_height
        self.thresh = thresh
        self.min_area_px = min_area_px
        self.scale = scale
        self.background: np.ndarray | None = None
        self.last_regions: list[np.ndarray] = []

    def _prep(self, img: np.ndarray) -> np.ndarray:
        small = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32), (0, 0), 2)

    def set_background(self, img: np.ndarray) -> None:
        self.background = self._prep(img)

    def regions(self, img: np.ndarray, ignore_mask: np.ndarray | None = None) -> list[np.ndarray]:
        """Board-frame outlines (at hand height) of whatever has appeared."""
        if self.background is None:
            self.set_background(img)
            return []
        cur = self._prep(img)
        diff = np.linalg.norm(cur - self.background, axis=2)
        mask = (diff > self.thresh).astype(np.uint8)
        if ignore_mask is not None:
            ig = cv2.resize(ignore_mask, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask[ig > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            if cv2.contourArea(c) * (1 / self.scale) ** 2 < self.min_area_px:
                continue
            px = c.reshape(-1, 2).astype(np.float64) / self.scale
            out.append(self.cam.pixel_to_board(px, self.hand_height)[:, :2])
        self.last_regions = out
        return out

    def path_clear(self, path_xy: np.ndarray, regions: list[np.ndarray] | None = None) -> bool:
        regions = self.last_regions if regions is None else regions
        if not regions:
            return True
        path = np.atleast_2d(np.asarray(path_xy, float))
        for poly in regions:
            for p in poly[:: max(1, len(poly) // 40)]:
                if _dist_to_polyline(p, path) < self.dilation:
                    return False
        return True

    def make_is_clear(self, grab: Callable[[], np.ndarray], arm_mask: Callable[[], np.ndarray | None] | None = None):
        """An is_clear callback for ArmController: grab a frame, look, answer."""

        def is_clear(path_xy: np.ndarray) -> bool:
            img = grab()
            regions = self.regions(img, arm_mask() if arm_mask else None)
            return self.path_clear(path_xy, regions)

        return is_clear


def _dist_to_polyline(p: np.ndarray, path: np.ndarray) -> float:
    if len(path) == 1:
        return float(np.linalg.norm(p - path[0]))
    best = np.inf
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(1e-9, np.dot(ab, ab)), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best
