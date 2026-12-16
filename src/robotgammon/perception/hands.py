"""Is anyone's hand in the way?

During the robot's turn nothing on the table should change except what the arm does.
I keep a background frame from the moment the arm started, and anything that differs
from it by a lot, outside the arm's own footprint and the spots it is moving checkers
from and to (`expected`), counts as an intrusion. A hand within `dilation` mm of the
arm's planned path pauses the arm (ArmController.is_clear). Without `expected`, two
checkers taken off one point and put on the next one along add up to a hand-sized
change that never goes away, and the arm waits for it forever.

While the human moves, the question is different: is a hand over the board right now?
Moved checkers change the picture for good, so there I keep the reference rolling:
every frame that is calm (nothing hand-sized, and the same as the frame before)
becomes the new background. A blob only counts as a hand if it is bigger than about
three checkers (`min_area_mm2`, measured at hand height), so a checker that moved
never looks like one.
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
                 thresh: float = 40.0, min_area_mm2: float = 3000.0, scale: float | None = None,
                 min_area_px: float | None = None):
        self.cam = cam
        self.dilation = dilation
        self.hand_height = hand_height
        self.thresh = thresh
        self._scale_px_per_mm = self._px_per_mm()
        self.min_area_px = min_area_px if min_area_px is not None else min_area_mm2 * self._scale_px_per_mm ** 2
        # I look for hands in a small copy of the picture, about 2 mm to a pixel whatever
        # the camera: a hand is big, and this runs five times a second while the arm moves.
        self.scale = scale if scale is not None else min(1.0, 0.5 / self._scale_px_per_mm)
        self.background: np.ndarray | None = None
        self._prev: np.ndarray | None = None
        self._still = 0
        self.last_regions: list[np.ndarray] = []
        # Board xy of the spots the robot itself is changing this turn, and how far round
        # each one a change is still mine (a checker's radius, plus where it really sat).
        self.expected: list = []
        self.expected_radius = 30.0
        self._expected_cache: tuple | None = None
        # Where the arm is in the current frame, as a mask (watch_for_hands sets it).
        self.arm_mask: Callable[[], np.ndarray | None] | None = None

    def _px_per_mm(self) -> float:
        """Image scale at hand height, near the middle of the view."""
        K = self.cam.intr.k
        centre = self.cam.pixel_to_board(np.array([[K[0, 2], K[1, 2]]]), self.hand_height)[0]
        pts = np.array([centre, centre + np.array([100.0, 0.0, 0.0])])
        px = self.cam.project(pts)
        return float(np.linalg.norm(px[1] - px[0])) / 100.0

    def _prep(self, img: np.ndarray) -> np.ndarray:
        small = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32), (0, 0), 2)

    def set_background(self, img: np.ndarray) -> None:
        """The table as it should look. Where the arm is in `img`, I keep the old
        reference instead: otherwise, the moment the arm moves off, the patch it was
        covering no longer matches and looks like a hand (it did, after every roll,
        with the arm still over the dice tray)."""
        cur = self._prep(img)
        arm = self.arm_mask() if self.arm_mask is not None else None
        if arm is not None and self.background is not None and self.background.shape == cur.shape:
            under = cv2.resize(arm, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            cur[under] = self.background[under]
        self.background = cur
        self._prev = self.background
        self._still = 0

    def watch(self, img: np.ndarray, settle_frames: int = 3) -> list[np.ndarray]:
        """Hands over the board now, with the rolling reference described above.

        Several checkers changed close together (a hit, a stack rebuilt) can add up to
        a hand-sized difference that never goes away. Nobody holds a hand perfectly
        still for `settle_frames` frames, so a table that has stopped changing that
        long becomes the reference whatever it shows."""
        regions = self.regions(img)
        cur = self._prep(img)
        still = self._prev is not None and \
            float(np.percentile(np.linalg.norm(cur - self._prev, axis=2), 99.5)) < self.thresh
        self._still = self._still + 1 if still else 0
        if still and (not regions or self._still >= settle_frames):
            self.background = cur
            regions = []
            self.last_regions = []
        self._prev = cur
        return regions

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
        if len(self.expected):
            mask[self._expected_mask(mask.shape) > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        # A hand over a board of similar colours breaks into pieces; close the gaps
        # (about 25 mm) so the pieces count as one hand.
        k = max(3, int(round(25.0 * self._scale_px_per_mm * self.scale)) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            if cv2.contourArea(c) * (1 / self.scale) ** 2 < self.min_area_px:
                continue
            px = c.reshape(-1, 2).astype(np.float64) / self.scale
            out.append(self.cam.pixel_to_board(px, self.hand_height)[:, :2])
        self.last_regions = out
        return out

    def _expected_mask(self, shape) -> np.ndarray:
        """The `expected` spots as a mask at working scale. Each is drawn at the board and
        at the top of a three-high stack, so parallax doesn't leave a crescent outside."""
        spots = np.asarray(self.expected, float).reshape(-1, 2)
        key = (shape, self.expected_radius, spots.round(1).tobytes())
        if self._expected_cache is not None and self._expected_cache[0] == key:
            return self._expected_cache[1]
        out = np.zeros(shape, np.uint8)
        for x, y in spots:
            for z in (0.0, 35.0):
                c, e = self.cam.project(np.array([[x, y, z], [x + self.expected_radius, y, z]]))
                r = int(np.ceil(np.linalg.norm(e - c) * self.scale))
                cv2.circle(out, tuple(int(round(v)) for v in c * self.scale), r, 255, -1)
        self._expected_cache = (key, out)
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
