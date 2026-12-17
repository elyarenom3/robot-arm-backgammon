"""One call to get a complete simulated rig: config, geometry, arm, table, controller
and manipulator, calibrated the same way the real one is."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..arm.controller import ArmController
from ..arm.motion import MotionLimits
from ..arm.sim import SimArm, SimArmParams
from ..calibration.fit import ErrorModel
from ..calibration.procedure import (
    CalibrationRun,
    calibrate,
    calibration_grid,
    collect_heights,
    fit_gravity_from_feedback,
    gravity_points,
)
from ..manip.primitives import Manipulator
from ..rig.config import RigConfig
from ..rig.frames import MountTransform
from ..rig.geometry import BoardGeometry
from .world import SimWorld


@dataclass
class SimRig:
    cfg: RigConfig
    geom: BoardGeometry
    arm: SimArm
    world: SimWorld
    ctl: ArmController
    manip: Manipulator
    model: ErrorModel | None = None
    run: CalibrationRun | None = None


def touch_off(rig: SimRig, xy=(250.0, 0.0), step: float = 0.5) -> float:
    """What I do with the jog tool on the real arm: lower the cup over the middle of the
    board until it touches, and take the height the arm thinks that is as the board's.
    Whatever is wrong with my numbers at that spot (the tool's length, the sag) is in it."""
    ctl = rig.ctl
    b = ctl.mount.arm_to_board([xy[0], xy[1], 0.0])
    z = 12.0
    ctl.move_to(np.array([b[0], b[1], z]))
    while rig.world.tip()[2] > 0.0 and z > -30.0:
        z -= step
        ctl.line([b[0], b[1], z], pitch=float(ctl.current[3]))
    h = -float(ctl.mount.board_to_arm(np.array([b[0], b[1], z]))[2])
    ctl.lift()
    ctl.mount = MountTransform(ctl.mount.base_xy, h, ctl.mount.yaw)
    return h


def build_sim_rig(seed: int = 0, calibrate_arm: bool = True, fast: bool = True, cfg: RigConfig | None = None,
                  arm_params: SimArmParams | None = None, mount_error: bool = True, sensor: bool = False,
                  gravity: bool = True, observe_noise: float = 0.15, p_miss: float = 0.0) -> SimRig:
    """A simulated rig, set up the way the real one is: touch the board once for its
    height, fit the sag, then calibrate against the camera. With `sensor` the vacuum has
    the pressure sensor my hand doesn't, and the heights get probed as well.

    `fast` moves the arm at about three times the config's speeds, which changes nothing
    about where things end up. Don't believe any times measured that way."""
    cfg = cfg or RigConfig.load()
    geom = BoardGeometry(cfg)
    arm = SimArm(arm_params or SimArmParams.for_config(cfg, seed))
    nominal = MountTransform.from_config(cfg)
    if mount_error:
        # Where I really clamped the arm is never quite where the config says.
        true_mount = MountTransform(nominal.base_xy + np.array([1.2, -0.8]), nominal.shoulder_height + 0.6,
                                    nominal.yaw + math.radians(0.3))
    else:
        true_mount = nominal
    world = SimWorld(geom, arm, true_mount, seed=seed, sensor=sensor, p_miss=p_miss)
    ctl = ArmController.from_config(cfg, arm)
    if fast:
        ctl.limits = MotionLimits(v_max=400, a_max=4000, v_descend=100, rate_hz=30)
    manip = Manipulator(ctl, world.vacuum, geom)
    rig = SimRig(cfg, geom, arm, world, ctl, manip)
    if calibrate_arm:
        touch = cfg.get("arm_mount.touch_xy") or (250.0, 0.0)
        touch_off(rig, touch)
        if gravity:
            ctl.gravity = fit_gravity_from_feedback(ctl, gravity_points(geom), touch_xy=touch)
        rng = np.random.default_rng(seed + 1)

        def observe(c):
            ctl.move_to(c)
            t = world.tip()
            ctl.lift()
            return t[:2] + rng.normal(0, observe_noise, 2)

        grid = calibration_grid(geom, 70.0)
        model, run = calibrate(ctl, observe, grid, candidates=calibration_grid(geom, 35.0), extra=6)
        if sensor:
            x0, y0, x1, y1 = geom.field_bounds()
            pts = np.array([[x, y, 0.0] for x in np.linspace(x0 + 40, x1 - 40, 4) for y in np.linspace(y0 + 40, y1 - 40, 3)])
            collect_heights(ctl, world.vacuum, pts, run)
            model = run.fit()
        ctl.correction = model.correction
        rig.model, rig.run = model, run
        ctl.park()
    return rig


def oracle_observer(world: SimWorld, noise: float = 0.3, seed: int = 0):
    """A stand-in for perception: the true position of the top of the checker that belongs
    in a slot, plus some measurement noise."""
    rng = np.random.default_rng(seed)

    def observe(slot, color):
        c = world.find_checker(slot, color)
        if c is None:
            return None
        return np.array([*(c.pos[:2] + rng.normal(0, noise, 2)), c.top])

    return observe
