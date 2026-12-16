"""Calibration procedures: collect (commanded, observed) pairs and fit an ErrorModel.

`observe` is whatever tells me where the cup really went for a command. On the rig I
place a calibration puck (a spare checker) and find its centre in the rectified image,
which measures what matters: where a placed checker ends up (carry.py turns that into
where the cup went). In the simulator it is the ground-truth tip plus camera noise.

Heights come from touching the board once, by hand (scripts/jog.py), plus the sag the
arm's own encoders can see. With a pressure sensor in the line I can also probe: lower the
cup with the pump running until it seals on the board.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..arm.controller import ArmController
from ..arm.gravity import GravityModel
from ..arm.vacuum import Vacuum
from ..rig.geometry import BoardGeometry
from .carry import CarriedFit
from .fit import ErrorModel

# observe(c) -> board xy, or None for "didn't see it". One that carries a checker about also
# has `picked_at`: where the checker was when it last picked it up (see carry.py).
Observer = Callable[[np.ndarray], np.ndarray | None]


def calibration_grid(geom: BoardGeometry, spacing: float = 60.0, z: float = 5.0, include_fixtures: bool = True) -> np.ndarray:
    """Commands covering the playing field and the off-board fixtures the arm visits."""
    x0, y0, x1, y1 = geom.field_bounds()
    m = 15.0
    xs = np.arange(x0 + m, x1 - m + 1e-6, spacing)
    ys = np.arange(y0 + m, y1 - m + 1e-6, spacing)
    pts = [[x, y, z] for x in xs for y in ys]
    if include_fixtures:
        for k in (0, 2, 12, 14):
            o = geom.off_slot(k)
            pts.append([o.x, o.y, z])
        for i in (0, 1):
            c = geom.cradle(i)
            pts.append([c.x, c.y, z])
        # Dice get picked anywhere in the tray, and a die face leaves only a few
        # millimetres of slack around the cup, so the tray gets its own little grid.
        x0, y0, x1, y1 = geom.dice_tray()
        for x in np.linspace(x0 + 15, x1 - 15, 3):
            for y in np.linspace(y0 + 15, y1 - 15, 3):
                pts.append([x, y, z])
    return np.array(pts, float)


@dataclass
class CalibrationRun:
    commanded: list[np.ndarray] = field(default_factory=list)
    observed: list[np.ndarray] = field(default_factory=list)
    picked: list[np.ndarray] = field(default_factory=list)  # only if a checker was carried
    z_commanded: list[np.ndarray] = field(default_factory=list)
    z_observed: list[float] = field(default_factory=list)
    skipped: list[np.ndarray] = field(default_factory=list)
    base_xy: np.ndarray | None = None  # of the arm, in the board frame
    carried_fit: CarriedFit | None = None

    @property
    def carried(self) -> bool:
        return bool(self.picked) and len(self.picked) == len(self.commanded)

    def fit(self, use_gp: bool = True, geom: BoardGeometry | None = None) -> ErrorModel:
        zc = np.array(self.z_commanded) if self.z_commanded else None
        zo = np.array(self.z_observed) if self.z_observed else None
        c, o = np.array(self.commanded), np.array(self.observed)
        if self.carried and len(c) >= 6:
            # What the cup itself did, worked out from what the checker did, at the points
            # I measured and at a few more so that it also holds between and around them.
            f = self.carried_fit = CarriedFit(c, np.array(self.picked), o, self.base_xy)
            lo, hi = c[:, :2].min(0), c[:, :2].max(0)
            if geom is not None:
                tray = geom.dice_tray()
                lo, hi = np.minimum(lo, tray[:2]), np.maximum(hi, tray[2:])
            xs, ys = (np.linspace(lo[i], hi[i], max(2, int((hi[i] - lo[i]) / 60.0) + 1)) for i in (0, 1))
            more = np.array([[x, y, c[:, 2].mean()] for x in xs for y in ys
                             if np.hypot(x - self.base_xy[0], y - self.base_xy[1]) > 90.0
                             and np.min(np.hypot(c[:, 0] - x, c[:, 1] - y)) > 30.0]).reshape(-1, 3)
            c = np.vstack([c, more])
            o = c[:, :2] + f.error(c)
        return ErrorModel.fit(c, o, zc, zo, use_gp=use_gp)

    def suggest(self, model: ErrorModel, candidates: np.ndarray, k: int) -> np.ndarray:
        """Where to measure next. With a carried checker the model is filled in between my
        points and looks sure of itself everywhere, so I go by the biggest gaps instead."""
        if not self.carried:
            return model.suggest(candidates, k)
        return ErrorModel(train_cmd=np.array(self.commanded)).suggest(candidates, k)


def collect(ctl: ArmController, observe: Observer, points: np.ndarray, run: CalibrationRun | None = None) -> CalibrationRun:
    run = run or CalibrationRun()
    run.base_xy = np.asarray(ctl.mount.base_xy, float)
    saved, ctl.correction = ctl.correction, None  # measure the raw arm
    try:
        for c in points:
            o = observe(np.asarray(c, float))
            if o is None:
                run.skipped.append(c)
                continue
            run.commanded.append(np.asarray(c, float))
            run.observed.append(np.asarray(o, float)[:2])
            if getattr(observe, "picked_at", None) is not None:
                run.picked.append(np.asarray(observe.picked_at, float)[:2])
    finally:
        ctl.correction = saved
    return run


def probe_surface(ctl: ArmController, vacuum: Vacuum, xy, z_start: float = 6.0, z_end: float = -8.0,
                  step: float = 0.5, settle: float = 0.15) -> float | None:
    """Commanded height at which the cup first seals on the board at xy, or None."""
    if not vacuum.has_sensor:
        raise ValueError("probing needs a pressure sensor: without one the cup can't tell when it touches")
    saved, ctl.correction = ctl.correction, None
    try:
        ctl.move_to(np.array([xy[0], xy[1], z_start]))
        vacuum.grip()
        z = z_start
        while z >= z_end - 1e-9:
            ctl.line([xy[0], xy[1], z], pitch=float(ctl.current[3]), speed=ctl.limits.v_descend / 2)
            ctl.driver.wait(settle)
            if vacuum.holding():
                return z
            z -= step
        return None
    finally:
        vacuum.release()
        ctl.lift()
        ctl.correction = saved


def collect_heights(ctl: ArmController, vacuum: Vacuum, points: np.ndarray, run: CalibrationRun | None = None,
                    surface_z: float = 0.0) -> CalibrationRun:
    run = run or CalibrationRun()
    for p in points:
        z = probe_surface(ctl, vacuum, p[:2])
        if z is None:
            run.skipped.append(p)
            continue
        run.z_commanded.append(np.array([p[0], p[1], z]))
        run.z_observed.append(surface_z)
    return run


def calibrate(ctl: ArmController, observe: Observer, points: np.ndarray, candidates: np.ndarray | None = None,
              extra: int = 6, vacuum: Vacuum | None = None, probe_points: np.ndarray | None = None,
              geom: BoardGeometry | None = None) -> tuple[ErrorModel, CalibrationRun]:
    """Grid pass, fit, then a few extra points where the GP is least sure, and refit.

    Heights, when I can probe them, come last: they get fitted on their own."""
    run = collect(ctl, observe, points)
    if candidates is not None and extra > 0:
        collect(ctl, observe, run.suggest(run.fit(geom=geom), candidates, extra), run)
    if vacuum is not None and probe_points is not None:
        collect_heights(ctl, vacuum, probe_points, run)
    return run.fit(geom=geom), run


@dataclass
class Verification:
    errors: np.ndarray
    tol: float

    @property
    def ok(self) -> bool:
        return bool(len(self.errors)) and float(self.errors.max()) <= self.tol

    @property
    def worst(self) -> float:
        return float(self.errors.max()) if len(self.errors) else math.inf


def verify(ctl: ArmController, model: ErrorModel, observe: Observer, points: np.ndarray, tol: float = 1.5) -> Verification:
    """Place at a few check points with the correction on; how far off did they land?"""
    saved, ctl.correction = ctl.correction, model.correction
    errs = []
    try:
        for p in points:
            o = observe(np.asarray(p, float))
            if o is not None:
                errs.append(float(np.linalg.norm(np.asarray(o)[:2] - p[:2])))
    finally:
        ctl.correction = saved
    return Verification(np.array(errs), tol)


def check_and_refit(ctl: ArmController, model: ErrorModel, run: CalibrationRun, observe: Observer,
                    check_points: np.ndarray, tol: float = 1.5,
                    geom: BoardGeometry | None = None) -> tuple[ErrorModel, Verification, bool]:
    """Start-of-game check. If anything is off by more than tol (the arm got bumped, a
    clamp crept) I re-measure the check points raw and refit with them weighted in."""
    v = verify(ctl, model, observe, check_points, tol)
    if v.ok:
        return model, v, False
    fresh = collect(ctl, observe, check_points)
    # Recent points describe the arm as it is now: drop older ones within 40 mm of them.
    keep = [i for i, c in enumerate(run.commanded)
            if np.min(np.linalg.norm(np.array(fresh.commanded)[:, :2] - c[:2], axis=1)) > 40.0]
    both = run.carried and fresh.carried
    merged = CalibrationRun([run.commanded[i] for i in keep] + fresh.commanded,
                            [run.observed[i] for i in keep] + fresh.observed,
                            [run.picked[i] for i in keep] + fresh.picked if both else [],
                            run.z_commanded, run.z_observed, base_xy=fresh.base_xy)
    new = merged.fit(geom=geom)
    return new, verify(ctl, new, observe, check_points, tol), True


def gravity_points(geom: BoardGeometry, z: float = 40.0) -> np.ndarray:
    """Poses all over the table for the sag fit, high enough to clear anything on it."""
    x0, y0, x1, y1 = geom.field_bounds()
    pts = [[x, y, z] for x in np.linspace(x0 + 15, x1 - 15, 5) for y in np.linspace(y0 + 20, y1 - 20, 4)]
    tx0, ty0, tx1, ty1 = geom.dice_tray()
    off = [geom.off_slot(k) for k in (0, 2, 12, 14)]
    pts += [[(tx0 + tx1) / 2, (ty0 + ty1) / 2, z]] + [[o.x, o.y, z] for o in off]
    return np.array(pts, float)


def fit_gravity_from_feedback(ctl: ArmController, points: np.ndarray, settle: float = 0.4,
                              touch_xy=None) -> GravityModel:
    """Sag as the arm's own encoders see it: command a pose, read T:105, compare heights.

    No camera needed. This only captures the part of the error the encoders can see
    (servo deflection under load), which is why the camera fit still runs after.

    touch_xy is where (arm frame) I lowered the cup until it touched, to find the board's
    height. The arm sagged there too, and that height already has the sag in it, so the
    model only adds what other places sag more than that one. None if the height was
    measured some other way, with a ruler say."""
    cmds, meas = [], []
    saved_c, saved_g = ctl.correction, ctl.gravity
    ctl.correction, ctl.gravity = None, None
    try:
        for p in points:
            pitch = ctl.move_to(np.asarray(p, float))
            ctl.driver.wait(settle)
            a = ctl.mount.board_to_arm(p)
            fb = ctl.driver.feedback()
            _, _, tz = ctl.kin.tool_from_firmware(fb.x, fb.y, fb.z, fb.pitch)
            cmds.append([a[0], a[1], a[2], pitch])
            meas.append(tz)
    finally:
        ctl.correction, ctl.gravity = saved_c, saved_g
    model = GravityModel.fit(ctl.kin, np.array(cmds), np.array(meas))
    sag = [model.sag(ctl.kin, *c) for c in cmds]
    off = np.array([c[2] for c in cmds]) - np.array(sag) - np.array(meas)
    model.residual, model.spread = float(np.sqrt((off**2).mean())), float(max(sag) - min(sag))
    if touch_xy is not None:
        model.coef[3] -= model.sag(ctl.kin, float(touch_xy[0]), float(touch_xy[1]), -ctl.mount.shoulder_height,
                                   ctl.preferred_pitch)
    return model
