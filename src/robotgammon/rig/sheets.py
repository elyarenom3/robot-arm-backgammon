"""Printable sheets at true size: the four corner markers the camera finds the board by,
and the ChArUco board for calibrating the camera.

    robotgammon rig sheets --out sheets/

They're SVGs measured in millimetres, so a browser prints them to scale (turn off
"fit to page", then check the 50 mm ruler on each sheet with a real ruler).
"""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from .config import RigConfig


def _ruler(x: float, y: float) -> str:
    ticks = "".join(f'<line x1="{x + i * 10}" y1="{y}" x2="{x + i * 10}" y2="{y - 3}" stroke="black" stroke-width="0.3"/>'
                    for i in range(6))
    return (f'<line x1="{x}" y1="{y}" x2="{x + 50}" y2="{y}" stroke="black" stroke-width="0.3"/>{ticks}'
            f'<text x="{x + 55}" y="{y}" font-size="3.5" font-family="sans-serif">50 mm: check this before you cut</text>')


def _page(w: float, h: float, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" fill="white"/>{body}</svg>\n')


def marker_cells(marker_id: int, dictionary: str = "DICT_4X4_50") -> np.ndarray:
    """The marker as a grid of cells, border included: True = black."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    n = d.markerSize + 2
    return cv2.aruco.generateImageMarker(d, int(marker_id), n) < 128


def markers_svg(cfg: RigConfig) -> str:
    """The corner markers, each in its white border with a cut line round it."""
    fid = cfg["fiducials"]
    size = float(fid["marker_size"])
    border = 6.0
    body = []
    for i, mid in enumerate(sorted(fid["markers"])):
        cells = marker_cells(mid, fid.get("dictionary", "DICT_4X4_50"))
        cell = size / cells.shape[0]
        x0 = 25.0 + (i % 2) * 85.0
        y0 = 30.0 + (i // 2) * 85.0
        body.append(f'<rect x="{x0 - border}" y="{y0 - border}" width="{size + 2 * border}" height="{size + 2 * border}" '
                    f'fill="none" stroke="#999" stroke-width="0.2" stroke-dasharray="2,1"/>')
        for r, c in zip(*np.nonzero(cells)):
            body.append(f'<rect x="{x0 + c * cell:.3f}" y="{y0 + r * cell:.3f}" width="{cell:.3f}" height="{cell:.3f}" '
                        f'fill="black" shape-rendering="crispEdges"/>')
        x, y = fid["markers"][mid]
        body.append(f'<text x="{x0}" y="{y0 + size + border + 6}" font-size="3.5" font-family="sans-serif">'
                    f'id {mid}: centre at ({x:g}, {y:g}) mm from the near-left field corner</text>')
    body.append(_ruler(25, 270))
    return _page(210, 297, "".join(body))


def charuco_svg(px_per_mm: int = 10) -> str:
    """The ChArUco board `rig camera` looks for, on a landscape A4 page."""
    import cv2

    from ..calibration.camera import charuco_board

    board = charuco_board()
    nx, ny = board.getChessboardSize()
    sq = float(board.getSquareLength())
    w, h = nx * sq, ny * sq
    img = board.generateImage((int(w * px_per_mm), int(h * px_per_mm)), marginSize=0, borderBits=1)
    ok, png = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("could not encode the ChArUco board")
    data = base64.b64encode(png.tobytes()).decode()
    x0, y0 = (297 - w) / 2, 22.0
    body = (f'<image x="{x0}" y="{y0}" width="{w}" height="{h}" preserveAspectRatio="none" '
            f'style="image-rendering:pixelated" href="data:image/png;base64,{data}"/>'
            f'<text x="{x0}" y="{y0 - 6}" font-size="4" font-family="sans-serif">ChArUco {nx} x {ny}, '
            f'{sq:g} mm squares. Stick it to something flat and stiff.</text>' + _ruler(x0, y0 + h + 12))
    return _page(297, 210, body)


def write_sheets(cfg: RigConfig, out: str | Path) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "markers.svg", out / "charuco.svg"]
    paths[0].write_text(markers_svg(cfg))
    paths[1].write_text(charuco_svg())
    return paths
