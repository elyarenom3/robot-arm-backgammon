"""Synthetic overhead camera images of the table.

I render through the same BoardCamera model the real pipeline calibrates, so parallax
and lens distortion come out right: a checker on top of a stack really is displaced in
the image the way it will be on the rig. The board itself is painted as a flat texture
and traced through the lens exactly; objects are 3D shapes projected point by point.

Everything cosmetic is randomised per image (lighting, colour cast, noise, blur, JPEG,
felt and checker colours) so detectors trained on these images don't learn the
renderer's quirks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..calibration.camera import BoardCamera, Intrinsics, look_at, view_plane
from ..core.position import Color
from ..rig.geometry import BoardGeometry

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# Board texture covers this region (board frame, mm) at TEX_MM per pixel.
TEX_REGION = (-90.0, -270.0, 650.0, 470.0)
TEX_MM = 1.0

CUBE_MARKER_BASE = 20  # cube faces carry ArUco ids 20..25 for 64(centred), 2, 4, 8, 16, 32
CUBE_VALUES = (1, 2, 4, 8, 16, 32)

PIP_LAYOUT = {
    1: [(0, 0)],
    2: [(-1, -1), (1, 1)],
    3: [(-1, -1), (0, 0), (1, 1)],
    4: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
    5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
    6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)],
}


@dataclass
class RenderStyle:
    felt: tuple[int, int, int] = (60, 110, 45)  # BGR
    point_a: tuple[int, int, int] = (190, 215, 230)
    point_b: tuple[int, int, int] = (40, 40, 150)
    frame: tuple[int, int, int] = (30, 55, 90)
    table: tuple[int, int, int] = (110, 140, 170)
    white: tuple[int, int, int] = (215, 228, 235)
    black: tuple[int, int, int] = (38, 36, 40)
    gain: float = 1.0
    cast: tuple[float, float, float] = (1.0, 1.0, 1.0)
    noise: float = 2.0
    blur: float = 0.0
    jpeg: int = 95
    vignette: float = 0.15
    shadow: float = 0.25
    light_dir: tuple[float, float] = (0.3, -0.2)

    @staticmethod
    def randomize(rng: np.random.Generator) -> RenderStyle:
        def jitter(c, s=18):
            return tuple(int(np.clip(v + rng.normal(0, s), 0, 255)) for v in c)

        base = RenderStyle()
        return RenderStyle(
            felt=jitter(base.felt), point_a=jitter(base.point_a), point_b=jitter(base.point_b),
            frame=jitter(base.frame), table=jitter(base.table, 25), white=jitter(base.white, 10),
            black=jitter(base.black, 8), gain=float(rng.uniform(0.75, 1.2)),
            cast=tuple(float(v) for v in rng.uniform(0.9, 1.1, 3)), noise=float(rng.uniform(1.0, 5.0)),
            blur=float(rng.uniform(0.0, 1.1)), jpeg=int(rng.integers(70, 98)), vignette=float(rng.uniform(0.0, 0.3)),
            shadow=float(rng.uniform(0.1, 0.4)), light_dir=tuple(float(v) for v in rng.uniform(-0.5, 0.5, 2)),
        )


def default_camera(width: int = 1280, height: int = 720, seed: int | None = None) -> BoardCamera:
    """Roughly where I mount the overhead camera: ~750 mm up, centred over the table."""
    intr = Intrinsics.guess(width, height, 84.0)
    intr.dist = np.array([-0.08, 0.02, 0.0, 0.0, 0.0])
    eye = np.array([275.0, 100.0, 760.0])
    target = np.array([275.0, 100.0, 0.0])
    if seed is not None:
        rng = np.random.default_rng(seed)
        eye = eye + rng.normal(0, [8, 8, 15])
        target = target + rng.normal(0, [6, 6, 0])
    return look_at(intr, eye, target)


class Renderer:
    def __init__(self, geom: BoardGeometry, cam: BoardCamera | None = None):
        if cv2 is None:
            raise ImportError("rendering needs OpenCV: pip install -e '.[vision]'")
        self.geom = geom
        self.cam = cam or default_camera()
        self._board_cache: dict = {}
        self.aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self._light = (0.3, -0.2)

    # ------------------------------------------------------------------ board texture
    def _tex_px(self, xy) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, float))
        x0, _, _, y1 = TEX_REGION
        return np.stack([(xy[:, 0] - x0) / TEX_MM, (y1 - xy[:, 1]) / TEX_MM], 1)

    def board_texture(self, style: RenderStyle, rng: np.random.Generator | None = None) -> np.ndarray:
        g = self.geom
        x0, y0, x1, y1 = TEX_REGION
        w, h = int((x1 - x0) / TEX_MM), int((y1 - y0) / TEX_MM)
        tex = np.empty((h, w, 3), np.uint8)
        tex[:] = style.table
        rng = rng or np.random.default_rng(0)
        grain = rng.normal(0, 6, (h, 1, 1)).astype(np.int16)
        tex = np.clip(tex.astype(np.int16) + grain, 0, 255).astype(np.uint8)

        def rect(r, color):
            a = self._tex_px([[r[0], r[3]]])[0].astype(int)
            b = self._tex_px([[r[2], r[1]]])[0].astype(int)
            cv2.rectangle(tex, tuple(a), tuple(b), color, -1)

        fx0, fy0, fx1, fy1 = g.field_bounds()
        rect((fx0 - 22, fy0 - 22, fx1 + 22, fy1 + 22), style.frame)
        rect((fx0, fy0, fx1, fy1), style.felt)
        for p in range(1, 25):
            poly = self._tex_px(g.point_polygon(p)).astype(np.int32)
            cv2.fillPoly(tex, [poly], style.point_a if p % 2 else style.point_b, cv2.LINE_AA)
        bx = g.bar_x
        rect((bx - g.bw / 2, fy0, bx + g.bw / 2, fy1), style.frame)
        # Robot's bear-off tray, the dice tray and the human's bear-off area.
        ox0, oy0, ox1, oy1 = g.off_region()
        rect((ox0 - 6, oy0 - 6, ox1 + 6, oy1 + 6), (70, 70, 75))
        rect((ox0, oy0, ox1, oy1), (105, 105, 110))
        tx0, ty0, tx1, ty1 = g.dice_tray()
        rect((tx0 - 6, ty0 - 6, tx1 + 6, ty1 + 6), (50, 50, 55))
        rect((tx0, ty0, tx1, ty1), (80, 85, 80))
        hx0, hy0, hx1, hy1 = g.fixtures["human_bearoff_region"]
        rect((hx0, hy0, hx1, hy1), tuple(int(v * 0.85) for v in style.table))
        # Fiducials, white border included.
        fid = g.cfg["fiducials"]
        size = float(fid["marker_size"])
        for mid, (cx, cy) in fid["markers"].items():
            rect((cx - size / 2 - 6, cy - size / 2 - 6, cx + size / 2 + 6, cy + size / 2 + 6), (250, 250, 250))
            n = int(round(size / TEX_MM))
            m = cv2.aruco.generateImageMarker(self.aruco, int(mid), n)
            a = self._tex_px([[cx - size / 2, cy + size / 2]])[0].astype(int)
            tex[a[1]:a[1] + n, a[0]:a[0] + n] = m[:, :, None]
        return tex

    def board_image(self, style: RenderStyle, key=None) -> np.ndarray:
        key = key if key is not None else (style.felt, style.point_a, style.point_b, style.frame, style.table)
        if key not in self._board_cache:
            if len(self._board_cache) > 8:
                self._board_cache.clear()
            tex = self.board_texture(style)
            self._board_cache[key] = view_plane(self.cam, tex, TEX_REGION, TEX_MM, 0.0, border=0)
        return self._board_cache[key].copy()

    # ------------------------------------------------------------------ shapes
    def _project(self, pts) -> np.ndarray:
        return self.cam.project(np.asarray(pts, float))

    def _circle3d(self, c, r, z, n=40, tilt=None) -> np.ndarray:
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        pts = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
        if tilt is not None:
            ax, ang = tilt
            ca, sa = math.cos(ang), math.sin(ang)
            ux, uy = math.cos(ax), math.sin(ax)
            # rotate about the horizontal axis (ux, uy, 0)
            k = np.array([ux, uy, 0.0])
            pts = pts * ca + np.cross(k, pts) * sa + np.outer(pts @ k, k) * (1 - ca)
        return pts + np.array([c[0], c[1], z])

    def _draw_checker(self, img, pos, color: Color, style: RenderStyle, tilted: bool, rng, thickness: float):
        r = self.geom.cd / 2
        base = np.array(style.white if color is Color.WHITE else style.black, float)
        base = np.clip(base + rng.normal(0, 4, 3), 0, 255)
        tilt = (rng.uniform(0, math.pi), math.radians(14)) if tilted else None
        bottom = self._circle3d(pos[:2], r, pos[2], tilt=tilt)
        top = self._circle3d(pos[:2], r, pos[2] + thickness, tilt=tilt)
        side = cv2.convexHull(np.vstack([self._project(bottom), self._project(top)]).astype(np.float32))
        cv2.fillConvexPoly(img, (side * 16).astype(np.int32), tuple(float(v) * 0.62 for v in base), cv2.LINE_AA, 4)
        top_px = self._project(top)
        cv2.fillPoly(img, [(top_px * 16).astype(np.int32)], tuple(float(v) for v in base), cv2.LINE_AA, 4)
        groove = self._project(self._circle3d(pos[:2], r * 0.72, pos[2] + thickness, tilt=tilt))
        cv2.polylines(img, [(groove * 16).astype(np.int32)], True, tuple(float(v) * 0.82 for v in base), 2, cv2.LINE_AA, 4)
        cv2.polylines(img, [(top_px * 16).astype(np.int32)], True, tuple(min(255.0, float(v) * 1.1 + 10) for v in base), 1, cv2.LINE_AA, 4)

    def _box_faces(self, center, size, height, yaw, tilt=0.0):
        """Corners of a box resting on the board, optionally tipped (a cocked die)."""
        h = size / 2
        corners = np.array([[sx * h, sy * h, sz] for sz in (0.0, height) for sy in (-1, 1) for sx in (-1, 1)])
        cy, sy_ = math.cos(yaw), math.sin(yaw)
        rz = np.array([[cy, -sy_, 0], [sy_, cy, 0], [0, 0, 1]])
        ct, st = math.cos(tilt), math.sin(tilt)
        rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
        pts = corners @ (rz @ rx).T
        pts[:, 2] -= pts[:, 2].min()
        pts += np.array([center[0], center[1], center[2]])
        faces = {"bottom": [0, 1, 3, 2], "top": [4, 5, 7, 6], "s0": [0, 1, 5, 4], "s1": [1, 3, 7, 5],
                 "s2": [3, 2, 6, 7], "s3": [2, 0, 4, 6]}
        return pts, faces

    def _draw_box(self, img, center, size, height, yaw, color, tilt=0.0, top_drawer=None):
        pts, faces = self._box_faces(center, size, height, yaw, tilt)
        eye = self.cam.center_board()
        order = []
        for name, idx in faces.items():
            q = pts[idx]
            n = np.cross(q[1] - q[0], q[3] - q[0])
            c = q.mean(0)
            if name == "bottom":
                continue
            if np.dot(n, c - pts.mean(0)) < 0:
                n = -n
            if np.dot(n, eye - c) <= 0:
                continue
            order.append((np.linalg.norm(eye - c), name, idx, n))
        light = np.array([self._light[0], self._light[1], 1.0])
        light /= np.linalg.norm(light)
        for _, name, idx, n in sorted(order, reverse=True):
            # Lambertian: a face tipped away from the light (a cocked die's top) comes
            # out darker than a flat one, as it does under a real lamp.
            nn = n / np.linalg.norm(n)
            shade = 0.35 + 0.65 * max(0.0, float(nn @ light)) / max(1e-6, float(light[2]))
            shade = min(1.0, shade)
            px = self._project(pts[idx])
            cv2.fillConvexPoly(img, (px * 16).astype(np.int32), tuple(float(v) * shade for v in color), cv2.LINE_AA, 4)
            if name == "top" and top_drawer is not None:
                top_drawer(img, pts[idx])

    def _draw_die(self, img, d: dict, size: float, rng):
        tilt = 0.0
        if d["cocked"]:
            # The simulator gives each cocked die its own tilt; scenes built by hand
            # (training data) just say "cocked" and get a random one.
            tilt = d.get("tilt") or math.radians(rng.uniform(18, 28))

        def pips(img, q):
            # q: 4 corners of the top face in 3D, in order around the face
            o, u, v = q[0], (q[1] - q[0]) / size, (q[3] - q[0]) / size
            for gx, gy in PIP_LAYOUT[d["value"]]:
                c3 = o + u * (size / 2 + gx * size * 0.27) + v * (size / 2 + gy * size * 0.27)
                ring = c3 + 1.9 * (np.cos(np.linspace(0, 2 * math.pi, 14))[:, None] * u +
                                   np.sin(np.linspace(0, 2 * math.pi, 14))[:, None] * v)
                cv2.fillPoly(img, [(self._project(ring) * 16).astype(np.int32)], (25, 25, 30), cv2.LINE_AA, 4)

        self._draw_box(img, d["pos"], size, size, d["yaw"], (235, 238, 240), tilt, pips)

    def _draw_cube(self, img, c: dict, size: float):
        value = c["value"]
        marker_id = CUBE_MARKER_BASE + CUBE_VALUES.index(value if value in CUBE_VALUES else 1)
        tex = cv2.aruco.generateImageMarker(self.aruco, marker_id, 60)
        tex = cv2.copyMakeBorder(tex, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)

        def face(img, q):
            src = np.array([[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]], np.float32)
            # Face corners in image order: q[3]=(-,+), q[2]=(+,+), q[1]=(+,-), q[0]=(-,-) at yaw 0
            dst = self._project(np.array([q[3], q[2], q[1], q[0]])).astype(np.float32)
            m = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(tex, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.warpPerspective(np.full(tex.shape, 255, np.uint8), m, (img.shape[1], img.shape[0]))
            img[mask > 128] = warped[mask > 128][:, None]

        self._draw_box(img, c["pos"], size, size, c.get("yaw", 0.0), (240, 240, 240), 0.0, face)

    def _draw_hand(self, img, poly: np.ndarray, rng):
        """A hand hovering ~60 mm over the table, as a skin-coloured blob."""
        z = 60.0
        pts = np.column_stack([poly, np.full(len(poly), z)])
        px = self._project(pts)
        skin = (int(rng.uniform(90, 140)), int(rng.uniform(130, 175)), int(rng.uniform(190, 235)))
        cv2.fillPoly(img, [(px * 16).astype(np.int32)], skin, cv2.LINE_AA, 4)

    def _draw_arm(self, img, tip: np.ndarray, mount_xy, shoulder_h: float):
        """The tool and forearm as thick grey bars from the cup up towards the arm."""
        top_tool = tip + np.array([0, 0, 120.0])
        base = np.array([mount_xy[0], mount_xy[1], shoulder_h + 120])
        for a, b, w in ((tip, top_tool, 26), (top_tool, base, 40)):
            seg = self._project(np.array([a, b]))
            scale = 700.0 / max(200.0, 760.0 - a[2])
            cv2.line(img, tuple((seg[0] * 16).astype(int)), tuple((seg[1] * 16).astype(int)), (75, 75, 80),
                     int(w * scale), cv2.LINE_AA, 4)

    def _shadows(self, img, items, style):
        """Soft contact shadows for everything on the board, drawn into one mask."""
        if style.shadow <= 0 or not items:
            return img
        off = np.array([style.light_dir[0], style.light_dir[1]]) * 8.0
        mask = np.zeros(img.shape[:2], np.uint8)
        for pos, radius in items:
            c = self._project(self._circle3d(np.asarray(pos[:2]) + off, radius * 1.05, 0.0, n=24))
            cv2.fillPoly(mask, [c.astype(np.int32)], 255)
        mask = cv2.GaussianBlur(mask, (0, 0), 4)
        return img * (1 - style.shadow * mask[..., None].astype(np.float32) / 255.0)

    # ------------------------------------------------------------------ the frame
    def render(self, snap: dict, style: RenderStyle | None = None, rng: np.random.Generator | None = None,
               draw_arm: bool = True, mount_xy=(242.0, -70.0), shoulder_h: float = 176.0) -> np.ndarray:
        rng = rng or np.random.default_rng(0)
        style = style or RenderStyle()
        self._light = style.light_dir
        img = self.board_image(style).astype(np.float32)
        objs = []
        for c in snap["checkers"]:
            objs.append((c["pos"][2], "checker", c))
        for d in snap["dice"]:
            objs.append((d["pos"][2], "die", d))
        if snap.get("cube") is not None:
            objs.append((snap["cube"]["pos"][2], "cube", snap["cube"]))
        eye = self.cam.center_board()
        objs.sort(key=lambda o: (round(o[0], 1), -np.linalg.norm(np.asarray(o[2]["pos"][:2]) - eye[:2])))
        shadows = [(o["pos"], self.geom.cd / 2 if kind == "checker" else float(self.geom.fixtures["die_size"]) * 0.6)
                   for z, kind, o in objs if z < 1.0]
        img = self._shadows(img, shadows, style)
        die = float(self.geom.fixtures["die_size"])
        cube = float(self.geom.fixtures["cube_size"])
        for _z, kind, o in objs:
            if kind == "checker":
                self._draw_checker(img, o["pos"], o["color"], style, o.get("tilted", False), rng, self.geom.ct)
            elif kind == "die":
                self._draw_die(img, o, die, rng)
            else:
                self._draw_cube(img, o, cube)
        if draw_arm and snap.get("tip") is not None:
            self._draw_arm(img, np.asarray(snap["tip"], float), mount_xy, shoulder_h)
        for h in snap.get("hands", []):
            self._draw_hand(img, np.asarray(h, float), rng)
        return self._finish(img, style, rng)

    def _finish(self, img: np.ndarray, style: RenderStyle, rng) -> np.ndarray:
        h, w = img.shape[:2]
        img = img * style.gain * np.array(style.cast, np.float32)[None, None, :]
        if style.vignette > 0:
            yy, xx = np.mgrid[0:h, 0:w]
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
            img = img * (1 - style.vignette * r2 / 2)[..., None]
        if style.blur > 0.05:
            img = cv2.GaussianBlur(img, (0, 0), style.blur)
        img = img + rng.normal(0, style.noise, img.shape)
        out = np.clip(img, 0, 255).astype(np.uint8)
        if style.jpeg < 100:
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, style.jpeg])
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return out


@dataclass
class SceneSpec:
    """Ground truth that goes with a rendered image (for training and scoring)."""

    white: tuple[int, ...]
    black: tuple[int, ...]
    dice: list[int] = field(default_factory=list)
    cocked: list[bool] = field(default_factory=list)
    cube_value: int = 1
