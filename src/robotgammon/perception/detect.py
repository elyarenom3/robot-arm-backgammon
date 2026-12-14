"""Finding checkers in the overhead image.

I rectify the image at the height of a checker's top face (so every top looks like a
circle of known size at a known scale) and vote for centres with a fixed-radius
Hough transform: each strong edge pixel votes one radius along its gradient in both
directions (a checker can be lighter or darker than what's around it). Peaks become
candidates; each is then scored on how much of its rim is really there and on how
uniform its inside is, and classified white or black from the colour of its centre.

This needs no training data at all. For the learned alternative (a small detector
trained on renderer output), see perception.learned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calibration.camera import BoardCamera, Rectifier
from ..core.position import Color
from ..rig.geometry import BoardGeometry

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class Detection:
    x: float  # board frame, mm
    y: float
    p_white: float  # probability it is a white checker (given it is a checker)
    score: float  # 0..1, how checker-like it looks
    region: tuple[str, object] = ("outside", None)
    rim: float = 0.0  # share of the rim with a radial edge
    sectors: int = 0  # how many of 8 sectors around the rim have edge support

    @property
    def color(self) -> Color:
        return Color.WHITE if self.p_white >= 0.5 else Color.BLACK


@dataclass
class DetectorParams:
    mm_per_px: float = 0.5
    edge_thresh: float = 18.0
    vote_blur: float = 1.5
    peak_frac: float = 0.28  # of a perfect rim's votes
    min_score: float = 0.78
    white_l: float = 150.0  # Lab L (0..255) splitting white from black checkers
    l_soft: float = 18.0


class CheckerDetector:
    def __init__(self, geom: BoardGeometry, cam: BoardCamera, params: DetectorParams | None = None,
                 regions: list[tuple[float, float, float, float]] | None = None):
        if cv2 is None:
            raise ImportError("detection needs OpenCV")
        self.geom = geom
        self.cam = cam
        self.p = params or DetectorParams()
        fx0, fy0, fx1, fy1 = geom.field_bounds()
        ox0, oy0, ox1, oy1 = geom.off_region()
        hx0, hy0, hx1, hy1 = geom.fixtures["human_bearoff_region"]
        self.regions = regions or [
            (fx0 - 5, fy0 - 5, fx1 + 5, fy1 + 5),
            (ox0 - 5, oy0 - 5, ox1 + 5, oy1 + 5),
            (hx0 - 5, hy0 - 5, hx1 + 5, hy1 + 5),
        ]
        z = geom.ct
        self.rects = [Rectifier(cam, r, self.p.mm_per_px, z) for r in self.regions]
        self.r_px = geom.cd / 2 / self.p.mm_per_px
        n = 64
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        self._ring = np.stack([np.cos(a), np.sin(a)], 1)

    @staticmethod
    def _gradients(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Colour gradient: per pixel, the Lab channel with the strongest edge wins.
        A black checker on a dark red point is nearly invisible in grey but obvious in a*."""
        best = None
        # Local contrast equalisation on lightness lifts dark-on-dark rims.
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(np.clip(lab[:, :, 0], 0, 255).astype(np.uint8)).astype(np.float32)
        for ch, w in ((-1, 1.0), (1, 1.6), (2, 1.6)):
            src = l_eq if ch < 0 else lab[:, :, ch]
            c = cv2.GaussianBlur(src, (0, 0), 1.0)
            gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) * w
            gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) * w
            m = cv2.magnitude(gx, gy)
            if best is None:
                best = [gx, gy, m]
            else:
                sel = m > best[2]
                best[0][sel], best[1][sel], best[2][sel] = gx[sel], gy[sel], m[sel]
        return best[0], best[1], best[2]

    def _votes(self, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        gx, gy, mag = self._gradients(lab)
        gray = lab[:, :, 0]
        ys, xs = np.nonzero(mag > self.p.edge_thresh * 4)
        acc = np.zeros(gray.shape, np.float32)
        if len(xs):
            m = mag[ys, xs]
            ux, uy = gx[ys, xs] / m, gy[ys, xs] / m
            for sgn in (1.0, -1.0):
                cx = np.round(xs + sgn * ux * self.r_px).astype(int)
                cy = np.round(ys + sgn * uy * self.r_px).astype(int)
                ok = (cx >= 0) & (cx < gray.shape[1]) & (cy >= 0) & (cy < gray.shape[0])
                np.add.at(acc, (cy[ok], cx[ok]), 1.0)
        acc = cv2.GaussianBlur(acc, (0, 0), self.p.vote_blur)
        return acc, mag, gx, gy

    def _peaks(self, acc: np.ndarray) -> list[tuple[int, int, float]]:
        perfect = 2 * np.pi * self.r_px / (2 * np.pi * self.p.vote_blur**2) * 0.5
        thresh = self.p.peak_frac * perfect
        k = int(self.r_px * 1.4) | 1
        dil = cv2.dilate(acc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        ys, xs = np.nonzero((acc >= dil) & (acc > thresh))
        out = sorted(((int(x), int(y), float(acc[y, x])) for x, y in zip(xs, ys)), key=lambda t: -t[2])
        kept: list[tuple[int, int, float]] = []
        for x, y, v in out:
            if all((x - a) ** 2 + (y - b) ** 2 > (1.5 * self.r_px) ** 2 for a, b, _ in kept):
                kept.append((x, y, v))
        return kept

    def _refine(self, mag: np.ndarray, gx: np.ndarray, gy: np.ndarray, x: float, y: float) -> tuple[float, float, float]:
        """Sub-pixel centre from the edge maxima along rays, plus rim coverage: the share
        of rays that find a strong edge pointing (within ~25 degrees) along the ray.
        Straight edges that merely touch the circle get few of those."""
        pts, hits = [], 0
        h, w = mag.shape
        cos_tol = np.cos(np.radians(25))
        for dx, dy in self._ring:
            best, best_r, best_p = 0.0, None, None
            for r in np.arange(self.r_px - 4, self.r_px + 4.01, 0.5):
                px, py = int(round(x + dx * r)), int(round(y + dy * r))
                if 0 <= px < w and 0 <= py < h and mag[py, px] > best:
                    best, best_r, best_p = mag[py, px], r, (px, py)
            if best_r is None or best <= self.p.edge_thresh * 3:
                continue
            g = np.array([gx[best_p[1], best_p[0]], gy[best_p[1], best_p[0]]]) / (best + 1e-6)
            if abs(g[0] * dx + g[1] * dy) >= cos_tol:
                hits += 1
                pts.append((x + dx * best_r, y + dy * best_r))
        cov = hits / len(self._ring)
        self._last_sectors = len({int(np.degrees(np.arctan2(py - y, px - x)) % 360 // 45) for px, py in pts})
        if len(pts) >= 12:
            p = np.array(pts)
            # algebraic circle fit
            a = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
            b = (p**2).sum(1)
            sol, *_ = np.linalg.lstsq(a, b, rcond=None)
            cx, cy = sol[0], sol[1]
            if np.hypot(cx - x, cy - y) < 5:
                return float(cx), float(cy), cov
        return float(x), float(y), cov

    def detect_rectified(self, img: np.ndarray, rect: Rectifier) -> list[Detection]:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
        acc, mag, gx, gy = self._votes(lab)
        out = []
        r_in = int(self.r_px * 0.5)
        ring_out = self._ring * self.r_px * 1.25
        for x, y, _ in self._peaks(acc):
            cx, cy, cov = self._refine(mag, gx, gy, x, y)
            x0, x1 = int(cx - r_in), int(cx + r_in)
            y0, y1 = int(cy - r_in), int(cy + r_in)
            if x0 < 0 or y0 < 0 or x1 >= img.shape[1] or y1 >= img.shape[0]:
                continue
            patch = lab[y0:y1, x0:x1].reshape(-1, 3)
            l_mean = float(np.median(patch[:, 0]))
            l_std = float(patch[:, 0].std())
            uniform = float(np.exp(-max(0.0, l_std - 8.0) / 18.0))
            # Inside versus just outside the rim, in colour: a real checker stands out
            # from at least part of its surroundings.
            inside = np.median(patch, 0)
            ox = np.clip((cx + ring_out[:, 0]).astype(int), 0, img.shape[1] - 1)
            oy = np.clip((cy + ring_out[:, 1]).astype(int), 0, img.shape[0] - 1)
            diffs = np.linalg.norm(lab[oy, ox] - inside, axis=1)
            contrast = float(np.clip(np.percentile(diffs, 75) / 40.0, 0, 1))
            sectors = self._last_sectors
            # The trap is an empty point: a 35 mm circle nearly fits the base of a 37 mm
            # triangle, and its three sides each look like a bit of rim. They never
            # support seven of the eight sectors around a circle; real checkers almost
            # always do (measured on rendered boards, see tests/test_perception.py).
            if not (sectors >= 7 or (cov >= 0.45 and sectors >= 6)):
                continue
            score = float(np.clip(0.45 * cov + 0.25 * sectors / 8 + 0.15 * uniform + 0.15 * contrast, 0, 1))
            if score < self.p.min_score:
                continue
            p_white = float(1 / (1 + np.exp(-(l_mean - self.p.white_l) / self.p.l_soft)))
            bx, by = rect.px_to_board([[cx, cy]])[0]
            out.append(Detection(float(bx), float(by), p_white, score, rim=cov, sectors=self._last_sectors))
        return out

    def detect(self, img: np.ndarray) -> list[Detection]:
        dets: list[Detection] = []
        for rect in self.rects:
            dets += self.detect_rectified(rect.rectify(img), rect)
        # Regions overlap a little at their margins; merge duplicates.
        merged: list[Detection] = []
        for d in sorted(dets, key=lambda d: -d.score):
            if all(np.hypot(d.x - m.x, d.y - m.y) > self.geom.cd * 0.6 for m in merged):
                merged.append(d)
        for d in merged:
            d.region = self.geom.locate(d.x, d.y)
            if d.region[0] == "outside":
                hx0, hy0, hx1, hy1 = self.geom.fixtures["human_bearoff_region"]
                if hx0 <= d.x <= hx1 and hy0 <= d.y <= hy1:
                    d.region = ("human_off", None)
        return merged

    def calibrate_colors(self, img: np.ndarray, white_xy, black_xy) -> None:
        """Set the white/black split from two checkers I know (e.g. on the bar at start)."""
        rect = self.rects[0]
        top = rect.rectify(img)
        lab = cv2.cvtColor(top, cv2.COLOR_BGR2Lab)
        vals = []
        for xy in (white_xy, black_xy):
            u, v = rect.board_to_px([xy])[0].astype(int)
            r = int(self.r_px * 0.5)
            vals.append(float(np.median(lab[v - r:v + r, u - r:u + r, 0])))
        self.p.white_l = 0.5 * (vals[0] + vals[1])
        self.p.l_soft = max(6.0, abs(vals[0] - vals[1]) / 6)
