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
from ..calibration.procedure import CalibrationRun, calibrate, calibration_grid, collect_heights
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


def build_sim_rig(seed: int = 0, calibrate_arm: bool = True, fast: bool = True, cfg: RigConfig | None = None,
                  arm_params: SimArmParams | None = None, mount_error: bool = True, probe: bool = True,
                  observe_noise: float = 0.15) -> SimRig:
    cfg = cfg or RigConfig.load()
    geom = BoardGeometry(cfg)
    arm = SimArm(arm_params or SimArmParams(seed=seed))
    nominal = MountTransform.from_config(cfg)
    if mount_error:
        # Where I really clamped the arm is never quite where the config says.
        true_mount = MountTransform(nominal.base_xy + np.array([1.2, -0.8]), nominal.shoulder_height + 0.6,
                                    nominal.yaw + math.radians(0.3))
    else:
        true_mount = nominal
    world = SimWorld(geom, arm, true_mount, seed=seed)
    ctl = ArmController.from_config(cfg, arm)
    if fast:
        ctl.limits = MotionLimits(v_max=400, a_max=4000, v_descend=100, rate_hz=30)
    manip = Manipulator(ctl, world.vacuum, geom)
    rig = SimRig(cfg, geom, arm, world, ctl, manip)
    if calibrate_arm:
        rng = np.random.default_rng(seed + 1)

        def observe(c):
            ctl.move_to(c)
            t = world.tip()
            ctl.lift()
            return t[:2] + rng.normal(0, observe_noise, 2)

        grid = calibration_grid(geom, 70.0)
        model, run = calibrate(ctl, observe, grid, candidates=calibration_grid(geom, 35.0), extra=6)
        if probe:
            x0, y0, x1, y1 = geom.field_bounds()
            pts = np.array([[x, y, 0.0] for x in np.linspace(x0 + 40, x1 - 40, 4) for y in np.linspace(y0 + 40, y1 - 40, 3)])
            collect_heights(ctl, world.vacuum, pts, run)
            model = run.fit()
        ctl.correction = model.correction
        rig.model, rig.run = model, run
        ctl.park()
    return rig


def oracle_observer(world: SimWorld, noise: float = 0.3, seed: int = 0):
    """A stand-in for perception: the true position of the checker that belongs in a
    slot, plus some measurement noise."""
    rng = np.random.default_rng(seed)

    def observe(slot, color):
        c = world.find_checker(slot, color)
        if c is None:
            return None
        return c.pos[:2] + rng.normal(0, noise, 2)

    return observe
