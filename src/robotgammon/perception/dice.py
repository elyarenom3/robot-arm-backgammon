"""Reading the dice in the tray.

I rectify the tray at the height of a die's top face, find the bright blobs, isolate
the top face from the shaded side faces that parallax reveals near the image edge,
count the pips and check that their layout matches the count. A die that is not
lying flat (its top face is not the expected square) is reported as cocked: the rule
is to reroll both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..calibration.camera import BoardCamera, Rectifier
from ..rig.geometry import BoardGeometry
from .render import PIP_LAYOUT

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class DieReading:
    value: int  # 0 if unreadable
    xy: tuple[float, float]  # board frame, centre of the top face
    cocked: bool
    confidence: float
    angle: float = 0.0
    aspect: float = 1.0
    short: float = 1.0  # shorter side of the top face over the expected side
    brightness: float = 1.0  # top face brightness relative to the brightest die in view
    silhouette: float = 0.0  # whole-die area over what a flat die there would show, minus 1
    offset: float = 0.0  # mm between the top face and where a flat die's top would be


@dataclass
class DiceReading:
    dice: list[DieReading] = field(default_factory=list)

    @property
    def values(self) -> list[int]:
        return [d.value for d in self.dice]

    @property
    def ok(self) -> bool:
        return len(self.dice) == 2 and all(d.value > 0 and not d.cocked and d.confidence > 0.6 for d in self.dice)

    @property
    def any_cocked(self) -> bool:
        return any(d.cocked for d in self.dice)


class DiceReader:
    max_aspect = 1.25  # hard limits; the fitted score below does the fine work
    min_short = 0.0

    def __init__(self, geom: BoardGeometry, cam: BoardCamera, mm_per_px: float = 0.25):
        self.geom = geom
        self.size = float(geom.fixtures["die_size"])
        x0, y0, x1, y1 = geom.dice_tray()
        inset = 3.0  # stay inside the tray walls; the rim around it is bright wood
        self.rect = Rectifier(cam, (x0 + inset, y0 + inset, x1 - inset, y1 - inset), mm_per_px, self.size)
        self.side_px = self.size / mm_per_px
        self._pats = self._patterns()
        self.cam = cam

    # The seven places a pip can be, in units of the pip spacing.
    SITES = np.array([(-1, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (1, 1)], float)

    @staticmethod
    def _patterns() -> list[tuple[int, np.ndarray]]:
        """(value, which of the 7 sites have a pip) for every value and both 90-degree
        orientations (2, 3 and 6 look different turned a quarter)."""
        out = []
        for v, layout in PIP_LAYOUT.items():
            seen = set()
            for k in range(4):
                c, s_ = round(np.cos(k * np.pi / 2)), round(np.sin(k * np.pi / 2))
                rot = {(int(c * x - s_ * y), int(s_ * x + c * y)) for x, y in layout}
                if any(p not in {tuple(map(int, q)) for q in DiceReader.SITES} for p in rot):
                    continue  # the 6 turned 90 degrees uses sites (0, +-1), which a 6 never has
                mask = np.array([tuple(map(int, q)) in rot for q in DiceReader.SITES])
                key = tuple(mask)
                if key not in seen:
                    seen.add(key)
                    out.append((v, mask))
        return out

    def _read_face(self, face: np.ndarray) -> tuple[int, float]:
        """Value of a square top-face crop: how dark is each of the seven pip sites,
        and which value (and orientation) explains that best. Confidence is the
        posterior of the winner, so two plausible readings give a low number."""
        n = face.shape[0]
        gray = cv2.GaussianBlur(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
        bright = float(np.percentile(gray[int(n * 0.1):int(n * 0.9), int(n * 0.1):int(n * 0.9)], 90))
        r = max(2, int(0.06 * n))
        dark = []
        for gx, gy in self.SITES:
            cx, cy = n / 2 + gx * 0.27 * n, n / 2 + gy * 0.27 * n
            patch = gray[int(cy - r):int(cy + r + 1), int(cx - r):int(cx + r + 1)]
            dark.append((bright - float(patch.mean())) / max(bright, 1.0))
        dark = np.array(dark)
        # Sites at (0, +-1) are never pips on a correctly aligned face: if they are dark
        # the crop is off, which the scores will reflect anyway.
        def logsig(x):
            return -np.logaddexp(0, -x)

        scores: dict[int, float] = {}
        for v, mask in self._pats:
            z = (dark - 0.3) / 0.07
            sc = float(np.where(mask, logsig(z), logsig(-z)).sum())
            scores[v] = max(scores.get(v, -1e9), sc)
        vals = np.array(list(scores.values()))
        post = np.exp(vals - vals.max())
        post /= post.sum()
        best = int(np.argmax(vals))
        return list(scores.keys())[best], float(post[best])

    def read(self, img: np.ndarray) -> DiceReading:
        top = self.rect.rectify(img)
        lab = cv2.cvtColor(top, cv2.COLOR_BGR2Lab)
        light = lab[:, :, 0].astype(np.float32)
        tray_level = float(np.median(light))
        top_level = float(np.percentile(light, 99.5))
        # Dice are the brightest things in the tray, whatever the lighting.
        blobs = (light > tray_level + max(20.0, 0.45 * (top_level - tray_level))).astype(np.uint8) * 255
        blobs = cv2.morphologyEx(blobs, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
        out = DiceReading()
        face_area = self.side_px**2
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 0.35 * face_area:
                continue
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if max(bw, bh) > 2.2 * self.side_px:
                continue  # two dice touching, or not a die at all
            region = labels == i
            # The top face is the brightest part of the blob; side faces are shaded.
            vals = light[region]
            hi = float(np.percentile(vals, 95))
            top_mask = (region & (light > hi * 0.86)).astype(np.uint8) * 255
            top_mask = cv2.morphologyEx(top_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            cnts, _ = cv2.findContours(top_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
            area_ratio = cv2.contourArea(cnt) / face_area
            aspect = max(w, h) / max(1.0, min(w, h))
            short = min(w, h) / self.side_px
            cocked = not (aspect < self.max_aspect and short > self.min_short and 0.75 < area_ratio < 1.3)
            src = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.float32)
            m = 96
            dst = np.array([[0, m], [0, 0], [m, 0], [m, m]], np.float32)
            face = cv2.warpPerspective(top, cv2.getPerspectiveTransform(src, dst), (m, m))
            value, conf = self._read_face(face)
            bx, by = self.rect.px_to_board([[cx, cy]])[0]
            sil, off = self._compare_flat(region, (bx, by), np.radians(ang))
            out.dice.append(DieReading(value, (float(bx), float(by)), cocked, conf, float(ang),
                                       float(aspect), float(short), float(np.percentile(face, 75)), sil, off))
        if out.dice:
            ref = max(self.flat_brightness or 0.0, max(d.brightness for d in out.dice))
            for d in out.dice:
                d.brightness /= max(ref, 1.0)
                d.cocked = d.cocked or self.cocked_score(d) > self.cocked_threshold
                if d.cocked:
                    d.confidence *= 0.5
        out.dice.sort(key=lambda d: d.xy[0])
        return out

    def _compare_flat(self, region: np.ndarray, top_xy, yaw: float) -> tuple[float, float]:
        """Render-and-compare: project a die lying flat with its top face where I see
        it, and compare its silhouette (top plus the side faces parallax shows) with the
        blob I actually found. A cocked die shows a side face that shouldn't be there."""
        h = self.size / 2
        c, s_ = np.cos(yaw), np.sin(yaw)
        corners = []
        for z in (0.0, self.size):
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                corners.append([top_xy[0] + c * sx * h - s_ * sy * h, top_xy[1] + s_ * sx * h + c * sy * h, z])
        px = self.cam.project(np.array(corners))
        on_plane = self.cam.pixel_to_board(px, self.size)[:, :2]
        hull = cv2.convexHull(self.rect.board_to_px(on_plane).astype(np.float32))
        expected = float(cv2.contourArea(hull))
        found = float(region.sum())
        ys, xs = np.nonzero(region)
        centroid = self.rect.px_to_board([[xs.mean(), ys.mean()]])[0]
        m = cv2.moments(hull)
        exp_c = self.rect.px_to_board([[m["m10"] / m["m00"], m["m01"] / m["m00"]]])[0] if m["m00"] else centroid
        return found / max(expected, 1.0) - 1.0, float(np.linalg.norm(centroid - exp_c))

    # Logistic score for "not lying flat" from the top face's shape and the
    # render-and-compare silhouette residual, fitted on 400 rendered dice (5-fold CV:
    # about 10% of flat dice flagged, 17% of cocked ones missed). The threshold leans
    # towards flagging because a needless reroll costs seconds and a misread costs a game.
    # The CNN in perception.learned does much better when its weights are available.
    cocked_coef = (30.16, -7.35, 0.93, -2.49)  # aspect-1, 1-short, silhouette, bias
    cocked_threshold = 0.3
    flat_brightness: float | None = None

    def cocked_score(self, d: DieReading) -> float:
        a, b, c, bias = self.cocked_coef
        z = a * (d.aspect - 1) + b * (1 - d.short) + c * d.silhouette + bias
        return float(1 / (1 + np.exp(-z)))
