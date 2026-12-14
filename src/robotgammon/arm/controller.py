"""Board-frame motion on top of any ArmDriver.

Every command goes through the same chain:
  board point -> + calibration correction -> arm frame (mount transform)
             -> pitch choice -> gravity compensation -> firmware target -> driver
so the layers above only ever think in board millimetres.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..rig.config import RigConfig
from ..rig.frames import MountTransform
from .driver import ArmDriver
from .gravity import GravityModel
from .kinematics import ArmKinematics, ToolModel
from .motion import MotionLimits, segment


class Unreachable(RuntimeError):
    pass


class SafetyPause(RuntimeError):
    """A hand stayed in the arm's way for too long."""


@dataclass
class ApproachStyle:
    """How every final approach ends, in arm terms: the base turns the last dtheta
    counter-clockwise and the arm reaches the last dr outwards, then the cup comes
    straight down. Same joint directions every time, so friction shows up as a
    constant offset that calibration absorbs.

    The final leg has to be longer than a whole friction band (up to 3 degrees at stock
    gains) or a joint that arrived from the wrong side never moves at all on it."""

    dtheta: float = math.radians(3.0)
    dr: float = 8.0
    dz: float = 15.0


@dataclass
class ArmController:
    driver: ArmDriver
    mount: MountTransform
    kin: ArmKinematics
    gravity: GravityModel | None = None
    correction: Callable[[np.ndarray], np.ndarray] | None = None
    limits: MotionLimits = field(default_factory=MotionLimits)
    approach_style: ApproachStyle = field(default_factory=ApproachStyle)
    z_safe: float = 60.0
    preferred_pitch: float = math.pi / 2
    min_pitch: float = math.radians(30)
    park_point: tuple[float, float, float] = (242.0, -40.0, 120.0)
    is_clear: Callable[[np.ndarray], bool] | None = None
    pause_timeout: float = 30.0
    roll: float = 0.0
    current: np.ndarray | None = None  # board x, y, z, pitch of the last command
    log: list[tuple[str, tuple]] = field(default_factory=list)

    @staticmethod
    def from_config(cfg: RigConfig, driver: ArmDriver, mount=None, **kw) -> ArmController:
        t = cfg["tool"]
        kin = ArmKinematics(ToolModel(float(t["down"]), float(t["radial"])))
        lim = MotionLimits(v_max=float(cfg.get("safety.max_speed", 150.0)),
                           v_descend=float(cfg.get("safety.descend_speed", 20.0)))
        park = cfg.get("arm_mount.park", [242.0, -40.0, 120.0])
        return ArmController(
            driver=driver, mount=mount or MountTransform.from_config(cfg), kin=kin, limits=lim,
            z_safe=float(cfg.get("heights.transit", 60.0)),
            preferred_pitch=math.radians(float(t.get("preferred_pitch_deg", 90.0))),
            min_pitch=math.radians(float(t.get("min_pitch_deg", 30.0))),
            park_point=tuple(park), **kw,
        )

    # ------------------------------------------------------------------ single commands
    def _arm_point(self, p: np.ndarray) -> np.ndarray:
        q = np.asarray(p[:3], float)
        if self.correction is not None:
            q = q + self.correction(q)
        return self.mount.board_to_arm(q)

    def pitch_for(self, p) -> float:
        a = self._arm_point(np.asarray(p, float))
        pitch = self.kin.choose_pitch(a[0], a[1], a[2], self.preferred_pitch, self.min_pitch)
        if pitch is None:
            raise Unreachable(f"board point {tuple(np.round(p[:3], 1))} is out of reach")
        return pitch

    def nearest_pitch(self, a: np.ndarray, pitch: float, margin: float = 0.0) -> float | None:
        """Reachable pitch closest to the one asked for (arm-frame point)."""
        step = math.radians(1)
        for k in range(0, 91):
            for cand in (pitch - k * step, pitch + k * step):
                if self.min_pitch - 1e-9 <= cand <= self.preferred_pitch + 1e-9 and \
                        self.kin.reachable(a[0], a[1], a[2], cand, margin):
                    return cand
        return None

    def send(self, p, pitch: float, gripper: float | None = None, adapt: bool = False) -> None:
        a = self._arm_point(np.asarray(p, float))
        if not self.kin.reachable(a[0], a[1], a[2], pitch, margin=0.0):
            alt = self.nearest_pitch(a, pitch) if adapt else None
            if alt is None:
                raise Unreachable(f"board point {tuple(np.round(p[:3], 1))} at pitch {math.degrees(pitch):.0f}")
            pitch = alt
        z = self.gravity.compensate(self.kin, a[0], a[1], a[2], pitch) if self.gravity else a[2]
        fx, fy, fz = self.kin.firmware_target(a[0], a[1], z, pitch)
        self.driver.move_to(fx, fy, fz, pitch, self.roll, gripper)
        self.current = np.array([p[0], p[1], p[2], pitch], float)

    # ------------------------------------------------------------------ state
    def measured(self) -> np.ndarray:
        """Where the arm reports the tool is, in the board frame (sag included, encoder
        and mount errors not: the arm cannot know those)."""
        fb = self.driver.feedback()
        tx, ty, tz = self.kin.tool_from_firmware(fb.x, fb.y, fb.z, fb.pitch)
        return self.mount.arm_to_board([tx, ty, tz])

    def sync(self) -> np.ndarray:
        fb = self.driver.feedback()
        tx, ty, tz = self.kin.tool_from_firmware(fb.x, fb.y, fb.z, fb.pitch)
        b = self.mount.arm_to_board([tx, ty, tz])
        self.current = np.array([b[0], b[1], b[2], fb.pitch])
        return self.current

    # ------------------------------------------------------------------ paths
    def _check_clear(self, path_xy: np.ndarray) -> None:
        if self.is_clear is None or self.is_clear(path_xy):
            return
        self.driver.hold()
        self.log.append(("pause", tuple(path_xy[-1])))
        waited = 0.0
        while waited < self.pause_timeout:
            self.driver.wait(0.1)
            waited += 0.1
            if self.is_clear(path_xy):
                self.log.append(("resume", (waited,)))
                return
        raise SafetyPause("hand in the workspace")

    def line(self, goal, pitch: float | None = None, speed: float | None = None, adapt: bool = False) -> None:
        """Straight line from the last command to goal (board frame), streamed.

        With adapt, waypoints that can't hold the interpolated pitch take the nearest
        pitch that works (fine in transit, never used for the final approach)."""
        if self.current is None:
            self.sync()
        start = self.current
        g_pitch = self.pitch_for(goal) if pitch is None else pitch
        goal4 = np.array([goal[0], goal[1], goal[2], g_pitch], float)
        pts = segment(start, goal4, self.limits, v_max=speed)
        self._check_clear(np.array([start[:2], goal4[:2]]))
        for i, w in enumerate(pts):
            if self.is_clear is not None and i % 6 == 5:
                self._check_clear(np.array([w[:2], goal4[:2]]))
            self.send(w[:3], float(w[3]), adapt=adapt)
        self.log.append(("line", tuple(np.round(goal4, 2))))

    def pre_point(self, target, pitch: float) -> np.ndarray:
        """Start of the final approach to target (board frame)."""
        a = self._arm_point(np.asarray(target, float))
        theta = math.atan2(a[1], a[0]) - self.approach_style.dtheta
        r = math.hypot(a[0], a[1]) - self.approach_style.dr
        pre_arm = np.array([r * math.cos(theta), r * math.sin(theta), a[2] + self.approach_style.dz])
        pre = self.mount.arm_to_board(pre_arm)
        if self.correction is not None:
            # _arm_point adds the correction again on the way down; take it off here.
            pre = pre - self.correction(pre)
        return pre

    def move_to(self, target, final_pitch: float | None = None, descend: bool = True) -> float:
        """Rise to z_safe, travel, then do the standard final approach to target.

        Returns the pitch used at the target."""
        target = np.asarray(target, float)
        if self.current is None:
            self.sync()
        pitch = self.pitch_for(target) if final_pitch is None else final_pitch
        if self.current[2] < self.z_safe - 0.5:
            self.lift()
        pre = self.pre_point(target, pitch)
        above = np.array([pre[0], pre[1], max(self.z_safe, pre[2])])
        self.line(above, pitch=self._transit_pitch(above, pitch), adapt=True)
        if not descend:
            return pitch
        self.line(pre, pitch=pitch)
        hover = np.array([target[0], target[1], pre[2]])
        self.line(hover, pitch=pitch, speed=self.limits.v_descend * 2)
        self.line(target, pitch=pitch, speed=self.limits.v_descend)
        return pitch

    def _transit_pitch(self, p, wanted: float) -> float:
        a = self._arm_point(np.asarray(p, float))
        if self.kin.reachable(a[0], a[1], a[2], wanted, margin=0.03):
            return wanted
        alt = self.nearest_pitch(a, wanted, margin=0.03)
        return self.pitch_for(p) if alt is None else alt

    def lift(self, dz: float | None = None, speed: float | None = None) -> None:
        if self.current is None:
            self.sync()
        z = self.z_safe if dz is None else self.current[2] + dz
        goal = np.array([self.current[0], self.current[1], z])
        self.line(goal, pitch=self._transit_pitch(goal, float(self.current[3])),
                  speed=speed or self.limits.v_descend * 3, adapt=True)

    def park(self) -> None:
        self.move_to(self.park_point, descend=False)
        self.line(self.park_point, adapt=True)
