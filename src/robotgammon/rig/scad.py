"""The numbers the printed parts in hardware/scad need, taken straight from the rig
config, so a tray I print ends up where the code thinks it is.

    python scripts/make_parts.py          # writes hardware/scad/rig_params.scad, renders STLs
"""

from __future__ import annotations

from .config import RigConfig
from .geometry import BoardGeometry

HEADER = """// Generated from configs/rig.yaml by scripts/make_parts.py. Don't edit this file:
// change the yaml and run the script again. Board frame, millimetres: origin at the
// near-left corner of the playing field, x to the right as the robot sees it, y away
// from the robot, z up from the playing surface.
"""


def _v(x) -> str:
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_v(v) for v in x) + "]"
    return f"{float(x):g}"


def scad_params(cfg: RigConfig) -> str:
    geom = BoardGeometry(cfg)
    fx = cfg["fixtures"]
    tool = cfg["tool"]
    mount = cfg["arm_mount"]
    fid = cfg["fiducials"]
    off = fx["bearoff_tray"]
    markers = [fid["markers"][k] for k in sorted(fid["markers"])]
    values = [
        ("field", [0.0, 0.0, geom.width, geom.depth], "playing field x0, y0, x1, y1"),
        ("bar", [geom.bar_x - geom.bw / 2, geom.bar_x + geom.bw / 2], "bar x0, x1"),
        ("checker_d", geom.cd, ""),
        ("checker_t", geom.ct, ""),
        ("die", fx["die_size"], "die edge"),
        ("cube", fx["cube_size"], "doubling cube edge"),
        ("dice_tray", fx["dice_tray"], "inside of the dice tray: x0, y0, x1, y1"),
        ("tower_mouth", fx["dice_tower"]["mouth"], "where the arm lets go of a die: x, y, rim height"),
        ("off_origin", off["origin"], "robot's bear-off tray: centre of slot 0"),
        ("off_pitch", off["pitch"], "slot spacing in x and y"),
        ("off_cols", off["cols"], ""),
        ("off_rows", off["rows"], ""),
        ("cradle", fx["dice_cradle"], "the two dice pockets"),
        ("cube_spots", [fx["cube"][k] for k in ("centre", "robot", "human")], "centre, robot side, human side"),
        ("human_off", fx["human_bearoff_region"], "where the human puts borne-off checkers"),
        ("arm_base", mount["base_xy"], "the arm's base axis"),
        ("shoulder_height", mount["shoulder_height"], "shoulder pivot above the playing surface"),
        ("park", mount["park"], "where the arm waits"),
        ("cup_d", tool["cup_diameter"], "suction cup"),
        ("cup_travel", tool["compliance"], "spring plunger travel"),
        ("tool_down", tool["down"], "cup tip below the wrist pitch axis, tool pointing down"),
        ("tool_radial", tool["radial"], "cup axis ahead of the wrist pitch axis"),
        ("marker_size", fid["marker_size"], "corner ArUco markers, black square"),
        ("markers", markers, "marker centres, ids 0-3"),
    ]
    lines = [HEADER]
    for name, val, note in values:
        tail = f"  // {note}" if note else ""
        lines.append(f"{name} = {_v(val)};{tail}")
    return "\n".join(lines) + "\n"


def footprints(cfg: RigConfig, wall: float = 4.0) -> dict[str, tuple[float, float, float, float]]:
    """Table footprint (x0, y0, x1, y1) of each printed part, as the .scad files draw
    them, for checking that nothing overlaps anything else or hides a marker."""
    geom = BoardGeometry(cfg)
    fx = cfg["fixtures"]
    x0, y0, x1, y1 = fx["dice_tray"]
    out = {"dice_tray": (x0 - wall, y0 - wall, x1 + wall, y1 + wall)}
    mx, my, _ = fx["dice_tower"]["mouth"]
    # Tower: 70 x 46 inside, 3 mm walls and a 15 mm flange, standing against the back
    # of the dice tray (its funnel overhangs the sides and back by another 25).
    out["dice_tower"] = (mx - 35 - 3 - 25, y0 - wall - 3 - 46 - 3 - 25, mx + 35 + 3 + 25, y0 - wall)
    ox0, oy0, ox1, oy1 = geom.off_region()
    out["bearoff_tray"] = (ox0 - 6, oy0 - 6, ox1 + 6, oy1 + 6)
    (ax, ay), (bx, by) = fx["dice_cradle"]
    half = float(fx["die_size"]) / 2 + 0.75 + 5.0
    out["dice_cradle"] = (min(ax, bx) - half, min(ay, by) - half, max(ax, bx) + half, max(ay, by) + half)
    return out


def overlaps(cfg: RigConfig) -> list[str]:
    """Pairs of parts whose footprints overlap, and parts that cover a marker."""
    fp = footprints(cfg)
    names = list(fp)
    bad = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = fp[a], fp[b]
            # the tower stands against the tray on purpose
            if {a, b} == {"dice_tower", "dice_tray"}:
                continue
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                bad.append(f"{a} overlaps {b}")
    fid = cfg["fiducials"]
    half = float(fid["marker_size"]) / 2 + 6  # the white border too
    for mid, (mx, my) in fid["markers"].items():
        for a, (x0, y0, x1, y1) in fp.items():
            if x0 < mx + half and mx - half < x1 and y0 < my + half and my - half < y1:
                bad.append(f"{a} covers marker {mid}")
    return bad
