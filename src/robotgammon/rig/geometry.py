"""Where everything physically is, in the board frame (mm).

Board frame: origin at the near-left corner of the playing field (near = robot side),
x to the right as the robot sees it, y away from the robot, z up from the board.

Points use White's absolute numbering (1..24). The robot's home board quadrant comes
from the config; the layout below is for `robot_home: right` and gets mirrored for
`left`:

        13 14 15 16 17 18 | bar | 19 20 21 22 23 24      far side (human)
        12 11 10  9  8  7 | bar |  6  5  4  3  2  1      near side (robot)

Checkers on a point fill slots from the edge inwards, five to a row. The sixth goes on
top of the first, and so on, so slot k sits at row position k % 5 and layer k // 5.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

from ..core.position import Color
from .config import RigConfig


class Place(enum.Enum):
    POINT = "point"
    BAR = "bar"
    OFF = "off"  # robot's bear-off tray (human checkers come off by hand)
    CRADLE = "cradle"
    TOWER = "tower"
    CUBE = "cube"


@dataclass(frozen=True)
class Slot:
    place: Place
    index: int = 0  # point number for POINT, colour for BAR, slot for OFF/CRADLE
    k: int = 0  # slot within the place (stack position)
    color: Color | None = None
    label: str = ""


@dataclass(frozen=True)
class Pose:
    """A target in the board frame: (x, y) centre and the z of the top surface there."""

    x: float
    y: float
    z: float

    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def xyz(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])


class BoardGeometry:
    def __init__(self, cfg: RigConfig | None = None):
        cfg = cfg or RigConfig.load()
        b = cfg["board"]
        self.cfg = cfg
        self.pw = float(b["point_width"])
        self.bw = float(b["bar_width"])
        self.depth = float(b["field_depth"])
        self.cd = float(b["checker_diameter"])
        self.ct = float(b["checker_thickness"])
        self.margin = float(b["slot_margin"])
        self.per_row = int(b["checkers_per_row"])
        self.robot_color = Color.WHITE if str(b["robot_color"]).lower() == "white" else Color.BLACK
        self.mirror = str(b["robot_home"]).lower() == "left"
        self.width = 12 * self.pw + self.bw
        f = cfg["fixtures"]
        self.fixtures = f
        self.bar_x = 6 * self.pw + self.bw / 2

    # ------------------------------------------------------------------ points
    def robot_point(self, abs_point: int) -> int:
        """Absolute (White) point number -> the robot's own point number."""
        return abs_point if self.robot_color is Color.WHITE else 25 - abs_point

    def point_x(self, abs_point: int) -> float:
        """Centre x of a point. Layout is defined in the robot's own numbering."""
        p = self.robot_point(abs_point)
        pw, bw = self.pw, self.bw
        if 1 <= p <= 6:
            x = 6 * pw + bw + (6 - p + 0.5) * pw
        elif 7 <= p <= 12:
            x = (12 - p + 0.5) * pw
        elif 13 <= p <= 18:
            x = (p - 13 + 0.5) * pw
        elif 19 <= p <= 24:
            x = 6 * pw + bw + (p - 19 + 0.5) * pw
        else:
            raise ValueError(f"bad point {abs_point}")
        return self.width - x if self.mirror else x

    def point_is_near(self, abs_point: int) -> bool:
        return self.robot_point(abs_point) <= 12

    def point_slot(self, abs_point: int, k: int) -> Pose:
        """Top-surface pose of the k-th checker (0-based) on a point."""
        row, layer = k % self.per_row, k // self.per_row
        dist = self.margin + (row + 0.5) * self.cd
        y = dist if self.point_is_near(abs_point) else self.depth - dist
        return Pose(self.point_x(abs_point), y, (layer + 1) * self.ct)

    def point_polygon(self, abs_point: int) -> np.ndarray:
        """The triangle of a point (for drawing and for assigning detections)."""
        x = self.point_x(abs_point)
        near = self.point_is_near(abs_point)
        base_y = 0.0 if near else self.depth
        tip_y = self.depth * 0.45 if near else self.depth * 0.55
        return np.array([[x - self.pw / 2, base_y], [x + self.pw / 2, base_y], [x, tip_y]])

    def point_region(self, abs_point: int) -> tuple[float, float, float, float]:
        """Rectangle (x0, y0, x1, y1) that a point's checkers occupy."""
        x = self.point_x(abs_point)
        if self.point_is_near(abs_point):
            return (x - self.pw / 2, 0.0, x + self.pw / 2, self.depth / 2)
        return (x - self.pw / 2, self.depth / 2, x + self.pw / 2, self.depth)

    # ------------------------------------------------------------------ bar and trays
    def bar_slot(self, color: Color, k: int) -> Pose:
        """Checkers on the bar: the robot's colour on the near half, the human's on the far half."""
        gap = float(self.fixtures["bar_center_gap"])
        offset = gap + (k % int(self.fixtures["bar_slots"]) + 0.5) * self.cd
        layer = k // int(self.fixtures["bar_slots"])
        near = color is self.robot_color
        y = self.depth / 2 - offset if near else self.depth / 2 + offset
        return Pose(self.bar_x, y, (layer + 1) * self.ct)

    def bar_region(self, color: Color) -> tuple[float, float, float, float]:
        x0, x1 = self.bar_x - self.bw / 2, self.bar_x + self.bw / 2
        if color is self.robot_color:
            return (x0, 0.0, x1, self.depth / 2)
        return (x0, self.depth / 2, x1, self.depth)

    def off_slot(self, k: int) -> Pose:
        t = self.fixtures["bearoff_tray"]
        cols = int(t["cols"])
        col, row = k % cols, k // cols
        ox, oy = t["origin"]
        px, py = t["pitch"]
        return Pose(ox + col * px, oy + row * py, self.ct)

    def off_region(self) -> tuple[float, float, float, float]:
        t = self.fixtures["bearoff_tray"]
        cols, rows = int(t["cols"]), int(t["rows"])
        ox, oy = t["origin"]
        px, py = t["pitch"]
        xs = [ox - abs(px) / 2, ox + (cols - 1) * px + np.sign(px) * abs(px) / 2]
        ys = [oy - np.sign(py) * abs(py) / 2, oy + (rows - 1) * py + np.sign(py) * abs(py) / 2]
        return (min(xs), min(ys), max(xs), max(ys))

    def human_off_slot(self, k: int) -> Pose:
        """Where the human's borne-off checkers go (they do it by hand; I only need this
        for the simulator and for reading the region)."""
        x0, y0, x1, y1 = self.fixtures["human_bearoff_region"]
        cols = max(1, int((x1 - x0) // self.cd))
        col, row = k % cols, k // cols
        rows = max(1, int((y1 - y0) // self.cd))
        layer, row = row // rows, row % rows
        return Pose(x0 + (col + 0.5) * self.cd, y1 - (row + 0.5) * self.cd, (layer + 1) * self.ct)

    def cradle(self, i: int) -> Pose:
        x, y = self.fixtures["dice_cradle"][i]
        return Pose(x, y, float(self.fixtures["die_size"]))

    def tower_mouth(self) -> Pose:
        x, y, z = self.fixtures["dice_tower"]["mouth"]
        return Pose(x, y, z)

    def dice_tray(self) -> tuple[float, float, float, float]:
        return tuple(self.fixtures["dice_tray"])

    def cube_pose(self, where: str) -> Pose:
        x, y = self.fixtures["cube"][where]
        return Pose(x, y, float(self.fixtures["cube_size"]))

    # ------------------------------------------------------------------ generic
    def pose(self, slot: Slot) -> Pose:
        if slot.place is Place.POINT:
            return self.point_slot(slot.index, slot.k)
        if slot.place is Place.BAR:
            return self.bar_slot(slot.color, slot.k)
        if slot.place is Place.OFF:
            if slot.color is not None and slot.color is not self.robot_color:
                return self.human_off_slot(slot.k)
            return self.off_slot(slot.k)
        if slot.place is Place.CRADLE:
            return self.cradle(slot.index)
        if slot.place is Place.TOWER:
            return self.tower_mouth()
        if slot.place is Place.CUBE:
            return self.cube_pose(slot.label or "centre")
        raise ValueError(slot)

    def field_bounds(self) -> tuple[float, float, float, float]:
        return (0.0, 0.0, self.width, self.depth)

    def locate(self, x: float, y: float) -> tuple[str, int | Color | None]:
        """Which region a board-frame point falls in: ("point", n), ("bar", colour),
        ("off", None), ("tray", None) or ("outside", None)."""
        for color in (Color.WHITE, Color.BLACK):
            x0, y0, x1, y1 = self.bar_region(color)
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "bar", color
        if 0 <= x <= self.width and 0 <= y <= self.depth:
            for p in range(1, 25):
                x0, y0, x1, y1 = self.point_region(p)
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return "point", p
            return "outside", None
        x0, y0, x1, y1 = self.off_region()
        if x0 <= x <= x1 and y0 <= y <= y1:
            return "off", None
        x0, y0, x1, y1 = self.dice_tray()
        if x0 <= x <= x1 and y0 <= y <= y1:
            return "tray", None
        return "outside", None
