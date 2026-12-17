"""Finding checkers in the overhead image.

I rectify the image at the height of a checker's top face (so every top looks like a
circle of known size at a known scale) and vote for centres with a fixed-radius
Hough transform: each strong edge pixel votes one radius along its gradient in both
directions (a checker can be lighter or darker than what's around it). Peaks become
candidates; each is then scored on how much of its rim is really there and on how
uniform its inside is, and classified white or black from how light its centre is. Where
the line between those two goes depends on the light in the room, so I take it from the
checkers in the picture.

Black checkers are the hard ones: on a dark point or on the bar, or with another black
one touching, much of the rim just isn't there to see. So they get a second look. The
ones I'm sure of show me what my black checkers look like in this very picture, and then
I look for discs of that colour with something else around them.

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
    lab: tuple[float, float, float] = (0.0, 0.0, 0.0)  # colour of its middle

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
    disc_fill: float = 0.9  # second look: how much of the disc has the black checkers' colour
    disc_alone: float = 0.55  # and how much more of it than of the ring around it
    disc_among: float = 0.3  # the same for one among other black ones, if it has some rim
    white_l: float = 150.0  # Lab L (0..255) splitting white from black, until I've seen both
    l_soft: float = 18.0


class CheckerDetector:
    def __init__(self, geom: BoardGeometry, cam: BoardCamera, params: DetectorParams | None = None,
                 regions: list[tuple[float, float, float, float]] | None = None):
        if cv2 is None:
            raise ImportError("detection needs OpenCV")
        self.geom = geom
        self.cam = cam
        self.p = params or DetectorParams()
        self.white_l, self.l_soft = self.p.white_l, self.p.l_soft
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
        k = int(1.4 * self.r_px)
        q = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) / self.r_px
        self._disc, self._around = ((m / m.sum()).astype(np.float32) for m in (q <= 0.88, (q >= 1.12) & (q <= 1.35)))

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

    def _refine(self, mag: np.ndarray, gx: np.ndarray, gy: np.ndarray, x: float, y: float,
                rim_shift: np.ndarray | None = None) -> tuple[float, float, float]:
        """Sub-pixel centre from the edge maxima along rays, plus rim coverage: the share
        of rays that find a strong edge pointing (within ~25 degrees) along the ray.
        Straight edges that merely touch the circle get few of those.

        rim_shift is how far (px) the checker's bottom rim looks shifted from its top one
        here. On the side facing the camera I see the checker's wall, and when that's the
        same colour as the top, the edge that stands out is the bottom rim, up to 5 mm
        from where the top ends. So an edge on that side can be either rim, and I take
        whichever reading makes the whole outline fit best."""
        ring = self._ring
        _, hit = self._rim(mag, gx, gy, np.array([x, y], float), self.r_px, 4.0)
        cov = float(hit.mean())
        ang = np.degrees(np.arctan2(ring[hit, 1], ring[hit, 0])) % 360 // 45
        self._last_sectors = len(set(ang.astype(int)))
        wall = np.zeros(len(ring)) if rim_shift is None else np.maximum(0.0, ring @ np.asarray(rim_shift, float))
        best, best_cost = (float(x), float(y)), np.inf
        for low in (np.zeros_like(wall), wall) if wall.max() > 1.0 else (np.zeros_like(wall),):
            c, r, cost = np.array([x, y], float), self.r_px, np.inf
            for reach in (6.0, 4.0, 3.0):
                pts, hit = self._rim(mag, gx, gy, c, r + low, reach)
                if hit.sum() < 12:
                    cost = np.inf
                    break
                c, r, cost = self._fit_outline(pts[hit], low[hit], c, r)
                cost = (cost * hit.sum() + 4.5**2 * (~hit).sum()) / len(hit)  # a missing edge is a bad edge
            if cost < best_cost and np.hypot(c[0] - x, c[1] - y) < 10.0:
                best, best_cost = (float(c[0]), float(c[1])), cost
        return best[0], best[1], cov

    def _fit_outline(self, p: np.ndarray, low: np.ndarray, c: np.ndarray, r: float) -> tuple[np.ndarray, float, float]:
        """A circle through the points p, give or take the ones that aren't rim. `low` is how
        much further out each point should be for being on the bottom rim."""
        for width in (12.0, 9.0, 6.0, 4.5, 4.5, 4.5):  # px; edges further off than this don't count
            d = p - c
            dist = np.linalg.norm(d, axis=1) + 1e-9
            off = dist - r - low
            w = np.where(np.abs(off) < width, (1 - (off / width) ** 2) ** 2, 0.0)
            j = np.column_stack([d / dist[:, None], np.ones(len(p))])
            # I know the radius, to a pixel or so (blur and shadows move every edge a bit).
            a = j.T @ (j * w[:, None]) + np.diag([1e-3, 1e-3, 4.0])
            step = np.linalg.solve(a, j.T @ (w * off) - np.array([0.0, 0.0, 4.0 * (r - self.r_px)]))
            c, r = c + step[:2], r + float(step[2])
        off = np.minimum(np.abs(np.linalg.norm(p - c, axis=1) - r - low), 4.5)
        return c, r, float((off**2).mean())

    def _rim(self, mag, gx, gy, c: np.ndarray, radius, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """The strongest edge along each ray from c within `reach` px of `radius` (one for
        all rays, or one each), and whether it's really a rim (strong, and across the ray)."""
        h, w = mag.shape
        r = np.broadcast_to(radius, len(self._ring))[:, None] + np.arange(-reach, reach + 0.01, 0.5)
        p = c + self._ring[:, None, :] * r[:, :, None]
        ix = np.round(p).astype(int)
        inside = (ix[..., 0] >= 0) & (ix[..., 0] < w) & (ix[..., 1] >= 0) & (ix[..., 1] < h)
        u, v = np.clip(ix[..., 0], 0, w - 1), np.clip(ix[..., 1], 0, h - 1)
        m = np.where(inside, mag[v, u], 0.0)
        n, k = np.arange(len(m)), m.argmax(1)
        best, u, v = m[n, k], u[n, k], v[n, k]
        along = np.abs(gx[v, u] * self._ring[:, 0] + gy[v, u] * self._ring[:, 1]) / (best + 1e-6)
        return p[n, k], (best > self.p.edge_thresh * 3) & (along >= np.cos(np.radians(25)))

    def _rim_shift(self, rect: Rectifier, x: float, y: float) -> np.ndarray:
        """How far the bottom rim of a checker at this pixel looks shifted from its top rim
        in the rectified picture (px): towards the point under the camera."""
        eye = self.cam.center_board()
        xy = rect.px_to_board([[x, y]])[0]
        away = (xy - eye[:2]) * self.geom.ct / max(float(eye[2]), 1.0)
        a, b = rect.board_to_px([xy, xy - away])
        return np.asarray(b - a, float)

    def _by_rim(self, lab: np.ndarray, rect: Rectifier) -> list[Detection]:
        acc, mag, gx, gy = self._votes(lab)
        out = []
        r_in = int(self.r_px * 0.5)
        ring_out = self._ring * self.r_px * 1.25
        for x, y, _ in self._peaks(acc):
            cx, cy, cov = self._refine(mag, gx, gy, x, y, self._rim_shift(rect, x, y))
            x0, x1 = int(cx - r_in), int(cx + r_in)
            y0, y1 = int(cy - r_in), int(cy + r_in)
            if x0 < 0 or y0 < 0 or x1 >= lab.shape[1] or y1 >= lab.shape[0]:
                continue
            patch = lab[y0:y1, x0:x1].reshape(-1, 3)
            l_std = float(patch[:, 0].std())
            uniform = float(np.exp(-max(0.0, l_std - 8.0) / 18.0))
            # Inside versus just outside the rim, in colour: a real checker stands out
            # from at least part of its surroundings.
            inside = np.median(patch, 0)
            ox = np.clip((cx + ring_out[:, 0]).astype(int), 0, lab.shape[1] - 1)
            oy = np.clip((cy + ring_out[:, 1]).astype(int), 0, lab.shape[0] - 1)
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
            bx, by = rect.px_to_board([[cx, cy]])[0]
            out.append(Detection(float(bx), float(by), 0.5, score, rim=cov, sectors=sectors,
                                 lab=(float(inside[0]), float(inside[1]), float(inside[2]))))
        return out

    def _tell_apart(self, found: list[Detection]) -> None:
        """White or black? There are light ones and dark ones, and I look for the split that
        keeps each kind closest together. With only one kind in the picture there's no
        telling, and then I go by the last picture that had both."""
        light = np.sort([d.lab[0] for d in found])
        if len(light) >= 2:
            n = np.arange(1, len(light))
            below, above = np.cumsum(light)[:-1] / n, np.cumsum(light[::-1])[:-1][::-1] / n[::-1]
            k = int(np.argmax(n * n[::-1] * (above - below) ** 2))
            if above[k] - below[k] > 60.0:
                self.white_l, self.l_soft = (above[k] + below[k]) / 2, (above[k] - below[k]) / 10
        for d in found:
            d.p_white = float(1 / (1 + np.exp(-(d.lab[0] - self.white_l) / self.l_soft)))

    def _by_colour(self, lab: np.ndarray, rect: Rectifier, sure: list[Detection]) -> list[Detection]:
        """The second look: discs the colour of the black checkers I'm sure of that stand
        apart from what's around them. Where the board itself is that dark nothing does, so there I find nothing
        rather than too much. One with black neighbours on all sides stands apart less, so
        there some rim has to speak for it too. White checkers don't need this (they stand out from all I
        put them on), and a light point can be exactly their colour."""
        black = [d.lab for d in sure if d.color is Color.BLACK]
        if len(black) < 3:  # too few to know what they look like
            return []
        off = np.linalg.norm(cv2.GaussianBlur(lab, (0, 0), 1.0) - np.median(black, 0).astype(np.float32), axis=2)
        match = np.clip((26.0 - off) / 12.0, 0, 1).astype(np.float32)
        inside = cv2.filter2D(match, -1, self._disc, borderType=cv2.BORDER_REPLICATE)
        alone = inside - cv2.filter2D(match, -1, self._around, borderType=cv2.BORDER_REPLICATE)
        k = int(self.r_px * 1.2) | 1
        top = cv2.dilate(alone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out = []
        grads = None
        for y, x in zip(*np.nonzero((alone >= top) & (inside >= self.p.disc_fill) & (alone >= self.p.disc_among))):
            bx, by = rect.px_to_board([[x, y]])[0]
            if any(np.hypot(d.x - bx, d.y - by) < self.geom.cd * 0.6 for d in sure):
                continue
            # What I see is the top and the near wall, so the top is half a wall further away.
            shift = self._rim_shift(rect, x, y)
            cx, cy = np.array([x, y]) - shift / 2
            grads = grads or self._gradients(lab)
            cx, cy, cov = self._refine(grads[2], grads[0], grads[1], cx, cy, shift)
            if alone[y, x] < self.p.disc_alone and (
                    cov < 0.4 or self._last_sectors < 5 or self.geom.locate(bx, by)[0] == "bar"):  # the bar can be that dark
                continue
            bx, by = rect.px_to_board([[cx, cy]])[0]
            out.append(Detection(float(bx), float(by), 0.0, float(alone[y, x]), rim=cov, sectors=self._last_sectors,
                                 lab=tuple(float(v) for v in lab[y, x])))
        return out

    def detect(self, img: np.ndarray) -> list[Detection]:
        views = [(cv2.cvtColor(rect.rectify(img), cv2.COLOR_BGR2Lab).astype(np.float32), rect) for rect in self.rects]
        sure = [d for lab, rect in views for d in self._by_rim(lab, rect)]
        self._tell_apart(sure)
        fainter = [d for lab, rect in views for d in self._by_colour(lab, rect, sure)]
        # Regions overlap a little at their margins; merge duplicates.
        merged: list[Detection] = []
        for d in sorted(sure, key=lambda d: -d.score) + sorted(fainter, key=lambda d: -d.score):
            if all(np.hypot(d.x - m.x, d.y - m.y) > self.geom.cd * 0.6 for m in merged):
                merged.append(d)
        for d in merged:
            d.region = self.geom.locate(d.x, d.y)
            if d.region[0] == "outside":
                hx0, hy0, hx1, hy1 = self.geom.fixtures["human_bearoff_region"]
                if hx0 <= d.x <= hx1 and hy0 <= d.y <= hy1:
                    d.region = ("human_off", None)
        return merged
