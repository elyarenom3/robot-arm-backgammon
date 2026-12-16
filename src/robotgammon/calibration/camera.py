"""Overhead camera: intrinsics, where it sits relative to the board, and rectification.

The board frame is pinned down by four ArUco markers just outside the corners of the
playing field (rig.yaml: fiducials). I print them so that a marker's "top" edge faces
+y (away from the robot); seen from above with the robot at the bottom, OpenCV's corner
order (top-left, top-right, bottom-right, bottom-left) is then
(-,+), (+,+), (+,-), (-,-) around the marker centre.

Everything that looks at the board goes through `BoardCamera`, which knows the full 3D
pose, not just a homography: checker tops are 11 mm above the surface, and at 700 mm
camera height that is about 5 mm of parallax near the edges if you ignore it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - vision extra not installed
    cv2 = None


def _need_cv2():
    if cv2 is None:
        raise ImportError("OpenCV is needed here: pip install -e '.[vision]'")
    return cv2


# ---------------------------------------------------------------------- intrinsics
@dataclass
class Intrinsics:
    k: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]  # width, height
    rms: float = 0.0

    def to_dict(self) -> dict:
        return {"k": self.k.tolist(), "dist": self.dist.ravel().tolist(), "size": list(self.size), "rms": self.rms}

    @staticmethod
    def from_dict(d: dict) -> Intrinsics:
        return Intrinsics(np.array(d["k"], float), np.array(d["dist"], float), tuple(d["size"]), d.get("rms", 0.0))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @staticmethod
    def load(path: str | Path) -> Intrinsics:
        return Intrinsics.from_dict(json.loads(Path(path).read_text()))

    @staticmethod
    def guess(width: int, height: int, hfov_deg: float = 70.0) -> Intrinsics:
        f = 0.5 * width / np.tan(np.radians(hfov_deg) / 2)
        k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        return Intrinsics(k, np.zeros(5), (width, height))


def charuco_board(squares: tuple[int, int] = (7, 5), square_mm: float = 30.0, marker_mm: float = 22.0,
                  dictionary: str = "DICT_5X5_100"):
    c = _need_cv2()
    d = c.aruco.getPredefinedDictionary(getattr(c.aruco, dictionary))
    return c.aruco.CharucoBoard(squares, square_mm, marker_mm, d)


def calibrate_charuco(images: list[np.ndarray], board, min_corners: int = 8) -> Intrinsics:
    """Intrinsics from photos of a ChArUco board (20-30 views at varied tilts is plenty)."""
    c = _need_cv2()
    det = c.aruco.CharucoDetector(board)
    objs, imgs, size = [], [], None
    for img in images:
        gray = img if img.ndim == 2 else c.cvtColor(img, c.COLOR_BGR2GRAY)
        if size is not None and size != (gray.shape[1], gray.shape[0]):
            raise ValueError(f"the photos are different sizes ({size} and {(gray.shape[1], gray.shape[0])})")
        size = (gray.shape[1], gray.shape[0])
        ch_corners, ch_ids, _, _ = det.detectBoard(gray)
        if ch_ids is None or len(ch_ids) < min_corners:
            continue
        obj, imgp = board.matchImagePoints(ch_corners, ch_ids)
        objs.append(obj.astype(np.float32))
        imgs.append(imgp.astype(np.float32))
    if len(objs) < 3:
        raise ValueError(f"only {len(objs)} usable ChArUco views")
    rms, k, dist, _, _ = c.calibrateCamera(objs, imgs, size, None, None)
    return Intrinsics(k, dist.ravel(), size, float(rms))


# ---------------------------------------------------------------------- markers
def aruco_detector(dictionary: str = "DICT_4X4_50"):
    c = _need_cv2()
    d = c.aruco.getPredefinedDictionary(getattr(c.aruco, dictionary))
    params = c.aruco.DetectorParameters()
    params.cornerRefinementMethod = c.aruco.CORNER_REFINE_SUBPIX
    return c.aruco.ArucoDetector(d, params)


def detect_markers(img: np.ndarray, detector) -> dict[int, np.ndarray]:
    c = _need_cv2()
    gray = img if img.ndim == 2 else c.cvtColor(img, c.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): cc.reshape(4, 2) for i, cc in zip(ids.ravel(), corners)}


def marker_corners_board(center, size: float, z: float = 0.0) -> np.ndarray:
    cx, cy = float(center[0]), float(center[1])
    h = size / 2
    return np.array([[cx - h, cy + h, z], [cx + h, cy + h, z], [cx + h, cy - h, z], [cx - h, cy - h, z]])


# ---------------------------------------------------------------------- board camera
@dataclass
class BoardCamera:
    intr: Intrinsics
    rvec: np.ndarray  # board -> camera
    tvec: np.ndarray
    reproj_px: float = 0.0
    markers_used: int = 0

    @property
    def r(self) -> np.ndarray:
        return _need_cv2().Rodrigues(np.asarray(self.rvec, float))[0]

    @staticmethod
    def from_correspondences(intr: Intrinsics, board_pts: np.ndarray, img_pts: np.ndarray) -> BoardCamera:
        c = _need_cv2()
        obj = np.asarray(board_pts, np.float64).reshape(-1, 3)
        img = np.asarray(img_pts, np.float64).reshape(-1, 2)
        ok, rvec, tvec = c.solvePnP(obj, img, intr.k, intr.dist, flags=c.SOLVEPNP_IPPE if np.allclose(obj[:, 2], 0) else c.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError("solvePnP failed")
        rvec, tvec = c.solvePnPRefineLM(obj, img, intr.k, intr.dist, rvec, tvec)
        proj, _ = c.projectPoints(obj, rvec, tvec, intr.k, intr.dist)
        err = float(np.sqrt(((proj.reshape(-1, 2) - img) ** 2).sum(1).mean()))
        return BoardCamera(intr, rvec.ravel(), tvec.ravel(), err, len(obj) // 4)

    @staticmethod
    def from_markers(img: np.ndarray, intr: Intrinsics, layout: dict[int, tuple[float, float]], size: float,
                     detector=None) -> BoardCamera | None:
        found = detect_markers(img, detector or aruco_detector())
        board_pts, img_pts = [], []
        for mid, centre in layout.items():
            if int(mid) in found:
                board_pts.append(marker_corners_board(centre, size))
                img_pts.append(found[int(mid)])
        if len(board_pts) < 2:
            return None
        return BoardCamera.from_correspondences(intr, np.vstack(board_pts), np.vstack(img_pts))

    # --- geometry
    def project(self, pts) -> np.ndarray:
        c = _need_cv2()
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        proj, _ = c.projectPoints(pts, self.rvec, self.tvec, self.intr.k, self.intr.dist)
        return proj.reshape(-1, 2)

    def center_board(self) -> np.ndarray:
        """Camera centre in the board frame."""
        return (-self.r.T @ np.asarray(self.tvec, float)).ravel()

    def pixel_to_board(self, px, z: float = 0.0) -> np.ndarray:
        """Intersect the viewing rays of pixel(s) with the plane at height z."""
        c = _need_cv2()
        px = np.asarray(px, np.float64).reshape(-1, 1, 2)
        norm = c.undistortPoints(px, self.intr.k, self.intr.dist).reshape(-1, 2)
        rays_cam = np.hstack([norm, np.ones((len(norm), 1))])
        rays = rays_cam @ self.r  # rotate into the board frame (R^T d for each row)
        o = self.center_board()
        s = (z - o[2]) / rays[:, 2]
        return o[None, :] + s[:, None] * rays

    def parallax_shift(self, xy, z: float) -> np.ndarray:
        """How far (mm, in the board plane) a point at height z appears displaced if you
        read it with the z=0 homography."""
        p = np.array([[xy[0], xy[1], z]])
        seen = self.pixel_to_board(self.project(p), 0.0)[0]
        return seen[:2] - np.asarray(xy[:2], float)


# ---------------------------------------------------------------------- rectification
@dataclass
class Rectifier:
    """Top-down view of a board region at a fixed scale, exact for points at height z.

    Pixel (u, v) of the output is board (x0 + (u + 0.5) * s, y1 - (v + 0.5) * s): image
    up is board +y (away from the robot), like looking down from behind the robot."""

    cam: BoardCamera
    region: tuple[float, float, float, float]  # x0, y0, x1, y1
    mm_per_px: float = 0.5
    z: float = 0.0

    def __post_init__(self):
        x0, y0, x1, y1 = self.region
        s = self.mm_per_px
        self.width = int(round((x1 - x0) / s))
        self.height = int(round((y1 - y0) / s))
        us = x0 + (np.arange(self.width) + 0.5) * s
        vs = y1 - (np.arange(self.height) + 0.5) * s
        gx, gy = np.meshgrid(us, vs)
        pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, self.z)], 1)
        proj = self.cam.project(pts).reshape(self.height, self.width, 2).astype(np.float32)
        self.map_x = np.ascontiguousarray(proj[..., 0])
        self.map_y = np.ascontiguousarray(proj[..., 1])

    def rectify(self, img: np.ndarray) -> np.ndarray:
        c = _need_cv2()
        return c.remap(img, self.map_x, self.map_y, c.INTER_LINEAR, borderMode=c.BORDER_CONSTANT)

    def board_to_px(self, xy) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, float))
        x0, _, _, y1 = self.region
        return np.stack([(xy[:, 0] - x0) / self.mm_per_px - 0.5, (y1 - xy[:, 1]) / self.mm_per_px - 0.5], 1)

    def px_to_board(self, uv) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, float))
        x0, _, _, y1 = self.region
        return np.stack([x0 + (uv[:, 0] + 0.5) * self.mm_per_px, y1 - (uv[:, 1] + 0.5) * self.mm_per_px], 1)

    def mm(self, d: float) -> float:
        return d / self.mm_per_px


def locate_tag(img: np.ndarray, cam: BoardCamera, tag_id: int, height: float, detector=None) -> np.ndarray | None:
    """Board-frame centre of an ArUco tag that sits flat at a known height (the tag on
    the tool, read during calibration)."""
    found = detect_markers(img, detector or aruco_detector())
    if tag_id not in found:
        return None
    centre_px = found[tag_id].mean(0)
    return cam.pixel_to_board(centre_px[None], height)[0]


# ---------------------------------------------------------------------- synthetic views
def look_at(intr: Intrinsics, eye, target, up=(0.0, 1.0, 0.0)) -> BoardCamera:
    """Camera at `eye` (board frame) looking at `target`, with image-up roughly `up`."""
    c = _need_cv2()
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    up = np.asarray(up, float)
    y = -(up - (up @ z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    r = np.stack([x, y, z])
    rvec = c.Rodrigues(r)[0].ravel()
    return BoardCamera(intr, rvec, -r @ eye)


def view_plane(cam: BoardCamera, texture: np.ndarray, region: tuple[float, float, float, float],
               mm_per_px: float, z: float = 0.0, border: int = 0) -> np.ndarray:
    """What `cam` sees of a flat texture lying at height z over `region` (texture pixel
    (u, v) = board (x0 + (u+0.5) s, y1 - (v+0.5) s), the same convention as Rectifier).
    Exact including lens distortion: I trace every image pixel back onto the plane."""
    c = _need_cv2()
    w, h = cam.intr.size
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    px = np.stack([us.ravel(), vs.ravel()], 1)
    pts = cam.pixel_to_board(px, z)
    x0, _, _, y1 = region
    mx = ((pts[:, 0] - x0) / mm_per_px - 0.5).reshape(h, w).astype(np.float32)
    my = ((y1 - pts[:, 1]) / mm_per_px - 0.5).reshape(h, w).astype(np.float32)
    return c.remap(texture, mx, my, c.INTER_LINEAR, borderMode=c.BORDER_CONSTANT, borderValue=border)
