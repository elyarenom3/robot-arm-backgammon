"""Do my settings make sense together? Asked before the arm moves.

Most mistakes in configs/local.yaml don't look like mistakes: a touch height copied with
its minus sign, a wrist roll that got lost when I pasted a new file over the old one, a
cup measured again after the arm was calibrated. Each of those shows up as a cup that
misses by a centimetre, half an hour later. So I look for them first.

`robotgammon rig settings` prints all of it; the other rig commands stop at the errors and
mention the warnings.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..core.position import Color
from .config import DEFAULT_PATH, RigConfig
from .geometry import BoardGeometry, Place, Slot

TOOL_RECORD = "tool.json"  # what scripts/measure_tool.py last measured
USED_RECORD = "calibrated_with.json"  # the settings `rig arm` last calibrated with

# The lowest, nearest-the-base bit of the shut jaws, from the arm's own drawings: how far
# along the tool it is, and how far to the base's side (with the cup on the other side).
JAW_TIP = (172.8, 9.2)


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def lines(self, notes: bool = True) -> list[str]:
        return ([f"! {t}" for t in self.errors] + [f"warning: {t}" for t in self.warnings]
                + (self.notes if notes else []))


def check_settings(cfg: RigConfig, calib_dir: str | Path | None = None) -> Report:
    rep = Report()
    _numbers(cfg, rep)
    if not rep.errors:
        _reach(cfg, rep)
        _bar(cfg, rep)
    if calib_dir is not None:
        _records(cfg, Path(calib_dir), rep)
    return rep


def snapshot(cfg: RigConfig) -> dict:
    """The settings an arm calibration only holds for."""
    t, a = cfg["tool"], cfg["arm_mount"]
    return {"tool": {k: t.get(k) for k in ("down", "radial", "roll_deg", "cup_lean_deg")},
            "arm_mount": {k: a.get(k) for k in ("base_xy", "shoulder_height", "touch_xy", "yaw_deg")}}


# ---------------------------------------------------------------------- one at a time
def _numbers(cfg: RigConfig, rep: Report) -> None:
    t, v, h = cfg["tool"], cfg.get("vacuum") or {}, cfg["heights"]
    height = float(cfg["arm_mount"]["shoulder_height"])
    if height < 0:
        rep.errors.append(f"arm_mount.shoulder_height is {height:g}. It's how far the board is below the shoulder, so "
                          "the touch height without its minus sign")
    elif not 90 <= height <= 260:
        rep.warnings.append(f"arm_mount.shoulder_height is {height:g} mm; I'd expect 110 to 200")
    if not 0 < float(t["down"]) < 400:
        rep.errors.append(f"tool.down is {t['down']:g} mm, which can't be right")
    elif not 160 <= float(t["down"]) <= 230:
        rep.warnings.append(f"tool.down is {t['down']:g} mm; with the cup past the jaws it should be 180 to 210")
    travel, press, let = float(t["compliance"]), float(h["pick_press"]), float(h["place_clearance"])
    if travel <= 0:
        rep.errors.append("tool.compliance is how far the bellows squash, so it has to be more than 0")
    if not 0 <= press <= travel:
        rep.warnings.append(f"heights.pick_press is {press:g} but the bellows only give {travel:g} mm; half of that is the "
                            "place to start")
    if let < -travel:
        rep.warnings.append(f"heights.place_clearance is {let:g}: further down than the {travel:g} mm the bellows give, so "
                            "a placed checker gets pushed into the board")
    if not 1.08 <= float(t["gripper_hold"]) <= 3.3:
        rep.errors.append(f"tool.gripper_hold is {t['gripper_hold']:g}; the jaw goes from 1.08 (open) to 3.14 (shut)")
    if not 0 < int(v.get("duty", 255)) <= 255:
        rep.errors.append(f"vacuum.duty is {v.get('duty')}; it goes from 1 to 255")
    for k in ("grip_wait", "release_wait"):
        if not 0 <= float(v.get(k, 0.3)) <= 5:
            rep.errors.append(f"vacuum.{k} is {v.get(k)} seconds")
    known = yaml.safe_load(DEFAULT_PATH.read_text())
    for section in ("tool", "vacuum", "heights", "arm_mount"):
        for k in (cfg.local.get(section) or {}):
            if k not in known[section]:
                rep.warnings.append(f"I don't know a setting called {section}.{k}. Is it spelled right?")


# ---------------------------------------------------------------------- all of it together
def spots(geom: BoardGeometry) -> list[tuple[str, np.ndarray]]:
    """Everywhere the cup has to go, with the height of what it's after."""
    me = geom.robot_color
    out = []
    for p in range(1, 25):
        out += [(f"point {p}", geom.pose(Slot(Place.POINT, p, k, me)).xyz()) for k in range(5)]
    for c in (Color.WHITE, Color.BLACK):
        out += [("the bar", geom.pose(Slot(Place.BAR, int(c), k, c)).xyz()) for k in range(3)]
    out += [("my bear-off tray", geom.off_slot(k).xyz()) for k in range(15)]
    x0, y0, x1, y1 = geom.dice_tray()
    m, die = 15.0, float(geom.fixtures["die_size"])
    out += [("the dice tray", np.array([x, y, die])) for x in (x0 + m, x1 - m) for y in (y0 + m, y1 - m)]
    cube = float(geom.fixtures["cube_size"])
    out += [("the cube", np.array([*geom.cube_pose(w).xy(), cube])) for w in ("centre", "robot", "human")]
    return out


def _reach(cfg: RigConfig, rep: Report) -> None:
    from ..arm.controller import ArmController, Unreachable
    from ..arm.sim import SimArm
    from ..manip.primitives import Heights

    geom = BoardGeometry(cfg)
    ctl = ArmController.from_config(cfg, SimArm())
    h = Heights.from_config(cfg)
    cant, tilts = [], []
    for name, p in spots(geom):
        try:
            tilts.append((abs(ctl.cup_tilt(ctl.approach_pitch(p - [0, 0, h.pick_press]))), name, p))
        except Unreachable:
            cant.append(name)
    m = geom.tower_mouth()
    try:
        ctl.pitch_for([m.x, m.y, m.z + float(geom.fixtures["die_size"]) + h.tower_clearance])
    except Unreachable:
        cant.append("the top of the dice tower")
    if cant:
        rep.errors.append(f"the arm can't reach {', '.join(sorted(set(cant)))} with these settings (tool.down, "
                          "shoulder_height and arm_mount.base_xy decide that)")
    if not tilts:
        return
    tilt, _, where = max(tilts, key=lambda t: t[0])
    names = sorted({n for t, n, _ in tilts if t > tilt - math.radians(1)}, key=lambda n: (len(n), n))
    pitch = ctl.approach_pitch(where - [0, 0, h.pick_press])
    # Somewhat above the spot, as far up as the arm can go at that angle.
    up = next((u for u in (40.0, 30.0, 20.0, 10.0) if ctl._reachable(ctl.mount.board_to_arm(where + [0, 0, u]), pitch, 0.03)), 0.0)
    a = ctl.mount.board_to_arm(where + [0, 0, up])
    rep.notes.append(f"furthest the cup has to lean: {math.degrees(tilt):.0f} degrees, at {' and '.join(names)}")
    rep.notes.append(f"  to try that one in scripts/jog.py: go {a[0]:.0f} {a[1]:.0f} {a[2]:.0f} {math.degrees(pitch + ctl.cup_lean):.0f} "
                     f"(that's {up:.0f} mm above the checker)")
    need = h.cup_radius * math.sin(tilt)
    if need > h.travel:
        rep.warnings.append(f"at that angle one side of the lip is {need:.1f} mm up, more than the {h.travel:g} mm the bellows "
                            "give: it won't seal there")
    t = cfg["tool"]
    clear = ((float(t["down"]) - JAW_TIP[0]) * math.sin(pitch) + (float(t["radial"]) - JAW_TIP[1]) * math.cos(pitch)
             - h.press(tilt))
    if clear < 1.0:
        rep.warnings.append(f"at that angle the jaw tips come within {max(0.0, clear):.0f} mm of the checkers next to the one "
                            "I'm picking: the cup should stick out further past them")


def _bar(cfg: RigConfig, rep: Report) -> None:
    """The doubling cube stands on the bar too. Is it clear of the checkers I put there?"""
    geom = BoardGeometry(cfg)
    half = float(geom.fixtures["cube_size"]) / 2
    for where in ("centre", "robot", "human"):
        cube = geom.cube_pose(where).xy()
        for c in (Color.WHITE, Color.BLACK):
            for k in range(int(geom.fixtures["bar_slots"])):
                xy = geom.pose(Slot(Place.BAR, int(c), k, c)).xy()
                gap = float(np.linalg.norm(np.maximum(np.abs(xy - cube) - half, 0.0))) - geom.cd / 2
                if gap < 3.0:
                    whose = "my" if c is geom.robot_color else "your"
                    rep.errors.append(f"{whose} bar checker {k + 1} and the doubling cube ({where}) would be "
                                      + (f"only {gap:.0f} mm apart" if gap > 0 else "in the same place")
                                      + ": fixtures.bar_center_gap, bar_slots and cube decide that")


def _records(cfg: RigConfig, calib: Path, rep: Report) -> None:
    """Against what I last measured, and what the arm was last calibrated with."""
    t = cfg["tool"]
    rec = _read(calib / TOOL_RECORD)
    if rec:
        off = [f"tool.{k} is {float(t.get(k, 0)):g} but I last measured {float(rec[k]):g}"
               for k, tol in (("down", 1.0), ("radial", 1.0), ("roll_deg", 3.0))
               if k in rec and abs(float(t.get(k, 0)) - float(rec[k])) > tol]
        if off:
            rep.warnings.append("; ".join(off) + " (scripts/measure_tool.py). Did a line get lost from configs/local.yaml?")
    used = _read(calib / USED_RECORD)
    if used:
        now = snapshot(cfg)
        changed = [f"{s}.{k}" for s in now for k in now[s] if k in used.get(s, {}) and now[s][k] != used[s][k]]
        if changed:
            rep.warnings.append(f"{', '.join(changed)} changed since I calibrated the arm: run `robotgammon rig arm` again")


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
