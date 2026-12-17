"""Is the overhead camera looking at everything it needs to, and can I trust the markers?

All of it comes from one picture. The four corner markers give me the camera's pose, the
pose tells me whether the board and the trays are inside the picture, and if they aren't,
which way to move the camera. Until the lens has been measured I go by a guess of how wide
it is. That only makes the height a guess too: what's in view comes out about the same.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..calibration.camera import (
    BoardCamera,
    Intrinsics,
    aruco_detector,
    detect_markers,
    marker_corners_board,
)
from ..rig.config import RigConfig
from ..rig.geometry import BoardGeometry

MARGIN = 0.01  # of the picture, to have left over round everything
LEAST_DETAIL = 0.85  # px per mm; scripts/bench_perception.py runs at 0.9, and I have no numbers below that
MOST_TILT = 10.0  # degrees
SQUINT = 0.10  # how far from square the picture may look before I call it stretched
# Rendered boards from very dim to blown out: past these I start to lose checkers, white
# ones on light points when it's too bright, and black ones when it's too dark.
MOST_BLOWN = 0.01  # share of the board that's pure white
LEAST_LIGHT = 150.0  # how light (0 to 255) the markers' white paper should come out


@dataclass
class Look:
    """What one picture tells me."""

    size: tuple[int, int]
    markers: list[int] = field(default_factory=list)
    n_markers: int = 4
    detail: float | None = None  # px per mm at the middle of the board
    height: float | None = None  # mm
    tilt: float | None = None  # degrees
    in_view: list[str] = field(default_factory=list)
    cut_off: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # with the markers or the picture
    advice: list[str] = field(default_factory=list)  # for moving the camera
    cam: BoardCamera | None = None

    @property
    def ok(self) -> bool:
        return not self.problems and not self.advice and not self.cut_off and len(self.markers) == self.n_markers

    def lines(self) -> list[str]:
        ids = " ".join(str(i) for i in self.markers)
        out = [f"markers: {len(self.markers)} of {self.n_markers}" + (f" (ids {ids})" if ids else "")]
        if self.detail is not None:
            out.append(f"detail: {self.detail:.1f} px per mm at the middle of the board")
        if self.height is not None:
            out.append(f"camera: about {round(self.height, -1):.0f} mm above the board, tilted {self.tilt:.0f}° from straight down")
        if self.in_view:
            out.append("in view: " + ", ".join(self.in_view))
        if self.cut_off:
            out.append("cut off: " + ", ".join(self.cut_off))
        out += [f"! {p}" for p in self.problems] + [f"next: {a}" for a in self.advice]
        if self.ok:
            out.append("ALL GOOD: fix the camera exactly where it is.")
        return out

    def short(self) -> str:
        n = len(self.in_view) + len(self.cut_off)
        head = f"markers {len(self.markers)}/{self.n_markers}, areas {len(self.in_view)}/{n}: "
        return head + ("ALL GOOD" if self.ok else "; ".join(self.problems + self.advice) or "not everything is in view")


def areas(cfg: RigConfig, geom: BoardGeometry) -> dict[str, np.ndarray]:
    """What has to be in the picture: corners (x, y, z) of each thing, at the bottom and
    at the height of whatever is in it."""
    fid = cfg["fiducials"]
    m = np.vstack([marker_corners_board(c, float(fid["marker_size"])) for c in fid["markers"].values()])
    boxes = {"dice tray": (geom.dice_tray(), float(geom.fixtures["die_size"])), "robot's bear-off tray": (geom.off_region(), geom.ct),
             "your bear-off area": (tuple(geom.fixtures["human_bearoff_region"]), 2 * geom.ct)}
    out = {"board and markers": m}
    for name, ((x0, y0, x1, y1), top) in boxes.items():
        out[name] = np.array([[x, y, z] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)) for z in (0.0, top)])
    return out


# ---------------------------------------------------------------------- the markers
def _fit(found: dict, layout: dict, size: float, turns: dict | None = None):
    """Homography picture -> board through these markers, and how far (mm) each corner is
    off it."""
    ids = list(found)
    px = np.vstack([np.roll(found[i], (turns or {}).get(i, 0), axis=0) for i in ids])
    mm = np.vstack([marker_corners_board(layout[i], size)[:, :2] for i in ids])
    h, _ = cv2.findHomography(px.astype(np.float64), mm)
    if h is None:
        return None, np.full(len(px), 1e9)
    return h, np.linalg.norm(_through(h, px) - mm, axis=1)


def _through(h: np.ndarray, pts) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), h).reshape(-1, 2)


def _pose(found: dict, layout: dict, size: float, intr: Intrinsics) -> BoardCamera:
    return BoardCamera.from_correspondences(intr, np.vstack([marker_corners_board(layout[i], size) for i in found]),
                                            np.vstack(list(found.values())))


def turned_or_swapped(found: dict, layout: dict, size: float, slack: float = 8.0) -> tuple[dict, list[str]]:
    """The markers the right way round and under their right names, and what was wrong.
    slack: mm that corners may be off by just because of the lens."""
    if len(found) < 3 or _fit(found, layout, size)[1].max() <= slack:
        return found, []
    ids = sorted(found)
    # Each marker's own corners, a quarter turn at a time.
    best = min((dict(zip(ids, t)) for t in itertools.product(range(4), repeat=len(ids))),
               key=lambda t: (_fit(found, layout, size, t)[1].max(), sum(map(bool, t.values()))))
    if _fit(found, layout, size, best)[1].max() <= slack:
        says = [f"marker {i} is turned round: it needs {['', 'a quarter turn', 'half a turn', 'a quarter turn the other way'][k]}"
                " (the top of its print faces away from the arm)" for i, k in best.items() if k]
        return {i: np.roll(found[i], best[i], axis=0) for i in ids}, says
    for p in itertools.permutations(ids):
        wrong = [i for i, j in zip(ids, p) if i != j]
        renamed = {j: found[i] for i, j in zip(ids, p)}
        if len(wrong) == 2 and _fit(renamed, layout, size)[1].max() <= slack:
            return renamed, [f"markers {wrong[0]} and {wrong[1]} are in each other's place"]
    return found, []


def out_of_place(found: dict, layout: dict, size: float, intr: Intrinsics, most: float) -> tuple[dict, list[str]]:
    """The markers without the one that isn't where it should be, if there is one: the one
    without which the others agree. most: mm I let pass."""
    if len(found) < 4:
        return found, []
    without = {i: _pose({j: c for j, c in found.items() if j != i}, layout, size, intr) for i in found}
    odd = min(found, key=lambda i: without[i].reproj_px)
    off = without[odd].pixel_to_board(found[odd].mean(0)[None], 0.0)[0][:2] - np.asarray(layout[odd], float)
    if np.hypot(*off) <= most:
        return found, []
    if _pose(found, layout, size, intr).reproj_px < 2.5 * without[odd].reproj_px:
        return found, ["the markers don't agree with each other. Are they flat, the right size, and where configs/rig.yaml says?"]
    return {i: c for i, c in found.items() if i != odd}, [f"marker {odd} is {np.hypot(*off):.0f} mm out of place: move it {_way(-off)}"]


def _way(d, step: float = 1.0) -> str:
    """A move in the board frame, in words. The arm is at the near side, the bear-off tray
    on the right."""
    out = []
    for v, plus, minus in ((d[1], "away from the arm", "towards the arm"),
                           (d[0], "towards the bear-off tray end", "towards the dice tower end")):
        v = round(float(v) / step) * step
        if abs(v) >= step:
            out.append(f"{abs(v):.0f} mm {plus if v > 0 else minus}")
    return " and ".join(out) or "a touch"


# ---------------------------------------------------------------------- the whole picture
def look(img: np.ndarray, cfg: RigConfig, intr: Intrinsics, measured: bool = False) -> Look:
    h, w = img.shape[:2]
    fid = cfg["fiducials"]
    layout = {int(k): tuple(v) for k, v in fid["markers"].items()}
    size = float(fid["marker_size"])
    out = Look((w, h), n_markers=len(layout))
    found = {i: c for i, c in detect_markers(img, aruco_detector(fid["dictionary"])).items() if i in layout}
    out.markers = sorted(found)
    if len(found) < 2:
        out.advice.append("get at least two of the corner markers in the picture. Is this the right camera (--list), is it over "
                          "the board, and is there enough light?")
        if img.mean() < 25:
            out.problems.append("the picture is nearly black")
        return out
    flat = {i: cv2.undistortPoints(c.reshape(-1, 1, 2).astype(np.float64), intr.k, intr.dist, P=intr.k).reshape(-1, 2)
            for i, c in found.items()}
    flat, out.problems = turned_or_swapped(flat, layout, size)

    geom = BoardGeometry(cfg)
    mid = np.array([geom.width / 2, geom.depth / 2])
    to_px = np.linalg.inv(_fit(flat, layout, size)[0])
    j = np.column_stack([(_through(to_px, [mid + d]) - _through(to_px, [mid - d]))[0] / 2 for d in (np.array([1.0, 0]), np.array([0, 1.0]))])
    out.detail = float(math.sqrt(abs(np.linalg.det(j))))
    real = {i: _distort(c, intr) for i, c in flat.items()}
    squash = float(np.linalg.norm(j[0]) / np.linalg.norm(j[1]))
    if abs(squash - 1) > SQUINT:
        # Either I'm looking at it from the side, or the picture got pulled out of shape.
        # Only one of those fits where the markers are.
        k = intr.k.copy()
        k[0, 0] *= squash
        pulled = _pose(real, layout, size, Intrinsics(k, intr.dist, intr.size))
        if pulled.reproj_px < 0.5 * _pose(real, layout, size, intr).reproj_px:
            out.problems.append(f"the picture is stretched (by {100 * (max(squash, 1 / squash) - 1):.0f}%, "
                                f"{'top to bottom' if squash < 1 else 'sideways'}): choose a size this camera really has, "
                                "1920 x 1080 say")
            return out
    if not out.problems:
        real, out.problems = out_of_place(real, layout, size, intr, 4.0 if measured else 6.0)
    cam = out.cam = _pose(real, layout, size, intr)
    eye = cam.center_board()
    out.height = float(eye[2])
    out.tilt = math.degrees(math.acos(min(1.0, abs(float(cam.r[2, 2])))))
    out.problems += _light(img, cam, geom, found, cfg["cameras"]["overhead"].get("exposure"))
    things = areas(cfg, geom)
    for name, pts in things.items():
        px = cam.project(pts)
        inside = (px > [w * MARGIN, h * MARGIN]).all() and (px < [w * (1 - MARGIN), h * (1 - MARGIN)]).all()
        (out.in_view if inside else out.cut_off).append(name)
    out.advice = _advice(out, cam, np.vstack(list(things.values())))
    missing = [str(i) for i in layout if i not in found]
    if missing and not out.advice:
        out.advice.append(f"find marker {' and '.join(missing)}: it should be in the picture. Is something on it, or shining on it?")
    return out


def _light(img: np.ndarray, cam: BoardCamera, geom: BoardGeometry, found: dict, exposure) -> list[str]:
    """Too bright or too dark to tell the checkers from the board?"""
    def inside(*outlines) -> np.ndarray:
        mask = np.zeros(img.shape[:2], np.uint8)
        for px in outlines:
            cv2.fillConvexPoly(mask, np.round(px).astype(np.int32), 1)
        return img[mask > 0]

    w, d = geom.width, geom.depth
    board = inside(cam.project(np.array([[0, 0, 0], [w, 0, 0], [w, d, 0], [0, d, 0]], float)))
    paper = float(np.percentile(inside(*found.values()).max(1), 90))
    setting = f"cameras.overhead.exposure by one (it's {exposure}; some cameras ignore it)" if exposure is not None else "its exposure"
    blown = float((board.min(1) >= 250).mean())
    if blown > MOST_BLOWN:
        return [f"it's too bright: {100 * blown:.0f}% of the board comes out pure white, and a white checker on a light point "
                f"disappears in that. Turn the light down or away, or lower {setting}"]
    if paper < LEAST_LIGHT:
        return [f"it's too dark: the white of the markers comes out grey ({paper:.0f} of 255), and black checkers get hard to see. "
                f"Turn up the light, or raise {setting}"]
    return []


def _distort(px: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """Back from where a perfect lens would have put it to where this one did."""
    n = np.column_stack([(px - intr.k[:2, 2]) / intr.k[[0, 1], [0, 1]], np.ones(len(px))])
    return cv2.projectPoints(n, np.zeros(3), np.zeros(3), intr.k, intr.dist)[0].reshape(-1, 2)


def _advice(o: Look, cam: BoardCamera, pts: np.ndarray) -> list[str]:
    """What to do with the camera, most useful first."""
    w, h = o.size
    out = []
    if o.tilt > MOST_TILT:
        out.append(f"level the camera: it's tilted {o.tilt:.0f}°, and it should look straight down")
    # Where a camera looking straight down, turned the way this one is, would have to be.
    turn = cam.r[:2, :2] / np.linalg.norm(cam.r[:2, :2], axis=1, keepdims=True)
    p = pts[:, :2] @ turn.T
    lo, hi = p.min(0), p.max(0)
    f = cam.intr.k[[0, 1], [0, 1]]
    room = np.array([w, h]) * (0.5 - 1.5 * MARGIN) / f
    need = float(((hi - lo) / 2 / room).max()) + pts[:, 2].max()
    ideal = np.linalg.solve(turn, (lo + hi) / 2)
    aim = cam.pixel_to_board([cam.intr.k[:2, 2]], 0.0)[0][:2]
    if o.cut_off:
        shift = ideal - aim
        spare = o.height / need
        if np.hypot(*shift) > 15.0 and o.tilt <= MOST_TILT:
            out.append("move the camera " + _way(shift, 10.0))
        if spare < 1.0:
            out.append(f"raise it by about {max(3, math.ceil(100 * (1 / spare - 1))):.0f}%")
        if not out:
            out.append("raise it by about 3%")
    elif o.detail < LEAST_DETAIL:
        lower = 100 * (1 - 1.03 * need / o.height)
        out.append(f"lower it by about {lower:.0f}%: it's too far away to read the dice" if lower > 5
                   else "use a bigger picture (cameras.overhead.resolution): this one is too coarse to read the dice")
    return out


# ---------------------------------------------------------------------- showing it
def draw(img: np.ndarray, o: Look, cfg: RigConfig) -> np.ndarray:
    """The picture with what I need drawn on it: green if all of it is in view, else red."""
    out = img.copy()
    thick = max(2, img.shape[1] // 600)
    if o.cam is not None:
        for name, pts in areas(cfg, BoardGeometry(cfg)).items():
            hull = cv2.convexHull(o.cam.project(pts * [1, 1, 0]).astype(np.float32)).astype(np.int32)
            color = (60, 200, 60) if name in o.in_view else (60, 60, 230)
            cv2.polylines(out, [hull], True, color, thick, cv2.LINE_AA)
            x, y = hull.reshape(-1, 2).min(0)
            cv2.putText(out, name, (int(np.clip(x, 5, img.shape[1] - 50)), int(np.clip(y - 8, 25, img.shape[0] - 5))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35 * thick, color, max(1, thick // 2), cv2.LINE_AA)
    return out
