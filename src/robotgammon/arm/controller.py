"""Board-frame motion on top of any ArmDriver.

Every command goes through the same chain:
  board point -> + calibration correction -> arm frame (mount transform)
             -> pitch choice -> gravity compensation -> firmware target -> driver
so the layers above only ever think in board millimetres.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..rig.config import RigConfig
from ..rig.frames import MountTransform
from .driver import ArmDriver
from .gravity import GravityModel
from .kinematics import FIRMWARE_TOOL, ArmKinematics, ToolModel, pitch_candidates
from .motion import MotionLimits, segment, trapezoid_profile

FW_KIN = ArmKinematics(FIRMWARE_TOOL)  # what the firmware itself solves with


def _segment_distance_to_origin(a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    L2 = float(d @ d)
    t = 0.0 if L2 < 1e-9 else min(1.0, max(0.0, -float(a @ d) / L2))
    return float(np.linalg.norm(a + t * d))


class Unreachable(RuntimeError):
    pass


class SafetyPause(RuntimeError):
    """A hand stayed in the arm's way for too long."""


APPROACH_JOINTS = ("base", "shoulder", "elbow", "wrist")


@dataclass
class ApproachStyle:
    """How every final approach ends.

    The last leg is planned in joint space: from a pre-pose where every joint sits
    `joint_delta` *below* its value at the hover point, all four joints move up to it
    together. Every joint therefore finishes moving in the same direction every time,
    whatever happened before, so its friction offset is the same every time and
    calibration can learn it. The cup then drops the last `hover` mm straight down;
    that short drop is too small to cross a friction band unpredictably.

    I first tried a Cartesian version (turn the base the last few degrees, reach out
    the last few mm). It gave good repeatability, but which way the wrist finished
    moving depended on where on the board the target was. The error field had
    millimetre steps in it that no smooth model could fit.

    joint_delta has to beat a whole friction band (up to 3 degrees at stock gains).

    I also keep the elbow bent by at least `min_elbow` on the way in. Near full stretch
    a millimetre of tip motion costs degrees of joint motion, and the pitch choice
    alone was enough to push the far half of the board right up against that."""

    joint_delta: float = math.radians(3.5)
    hover: float = 6.0
    min_elbow: float = math.radians(25)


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
    min_transit_radius: float = 110.0  # keep the tip this far from the base axis in transit
    preferred_pitch: float = math.pi / 2
    min_pitch: float = math.radians(30)
    max_pitch: float = math.radians(110)
    park_point: tuple[float, float, float] = (242.0, -40.0, 120.0)
    is_clear: Callable[[np.ndarray], bool] | None = None
    paused: Callable[[], bool] | None = None  # the human pressed pause: hold still until resumed
    pause_timeout: float = 30.0
    # Called when something has blocked my path for pause_timeout. True means the human
    # says carry on (the callback has dealt with whatever it was); anything else stops me.
    on_blocked: Callable[[], bool] | None = None
    roll: float = 0.0  # where the wrist roll should be (the cup works at tool_roll)
    tool_roll: float = 0.0
    roll_rate: float = 2.0  # rad/s: a quarter turn of the gripper shouldn't be a whip
    swing_rate: float = 1.0  # rad/s: the same for the base, when it swings the arm round
    # How far the cup leans outwards from the gripper's own axis, as it's mounted.
    cup_lean: float = 0.0
    jaw_hold: float = 3.14  # jaw angle while the cup works
    current: np.ndarray | None = None  # board x, y, z, pitch of the last command
    # Board xyz of my recent commands, newest last, plus where the arm really was after a
    # hold. The camera sees the arm a little behind its commands (frame latency, and the
    # arm lagging its setpoints), so masking the arm out of an image wants all of these.
    trail: deque = field(default_factory=lambda: deque(maxlen=120))
    # Board xy of whatever is_clear last found in my way (its caller fills this in).
    blocked_by: list = field(default_factory=list)
    log: list[tuple] = field(default_factory=list)
    # Called after every command with (board x, y, z, pitch) and the gripper (None: as
    # it was). The game recorder listens here.
    on_send: list = field(default_factory=list)
    _roll_now: float | None = None  # the wrist roll I last sent (or read, after a sync)

    @staticmethod
    def from_config(cfg: RigConfig, driver: ArmDriver, mount=None, **kw) -> ArmController:
        t = cfg["tool"]
        kin = ArmKinematics(ToolModel(float(t["down"]), float(t["radial"])))
        lean = float(t.get("cup_lean_deg", 0.0))
        roll = math.radians(float(t.get("roll_deg", 0.0)))
        # Every command carries a jaw angle. This is the one that keeps the jaw out of
        # the cup's way without its servo pushing against something all game.
        driver.gripper = float(t.get("gripper_hold", driver.gripper))
        kw.setdefault("jaw_hold", driver.gripper)
        lim = MotionLimits(v_max=float(cfg.get("safety.max_speed", 150.0)),
                           v_descend=float(cfg.get("safety.descend_speed", 20.0)))
        park = cfg.get("arm_mount.park", [242.0, -40.0, 120.0])
        return ArmController(
            driver=driver, mount=mount or MountTransform.from_config(cfg), kin=kin, limits=lim,
            z_safe=float(cfg.get("heights.transit", 60.0)),
            preferred_pitch=math.radians(float(t.get("preferred_pitch_deg", 90.0)) - lean),
            min_pitch=math.radians(float(t.get("min_pitch_deg", 30.0))),
            max_pitch=math.radians(float(t.get("max_pitch_deg", 110.0))),
            park_point=tuple(park), **{"roll": roll, "tool_roll": roll, "cup_lean": math.radians(lean), **kw},
        )

    def cup_tilt(self, pitch: float) -> float:
        """How far from straight down the cup itself points at this gripper pitch
        (radians, negative = leaning out, away from the base)."""
        return pitch + self.cup_lean - math.pi / 2

    # ------------------------------------------------------------------ single commands
    def _arm_point(self, p: np.ndarray) -> np.ndarray:
        q = np.asarray(p[:3], float)
        if self.correction is not None:
            q = q + self.correction(q)
        return self.mount.board_to_arm(q)

    def _lifted_z(self, a, pitch: float) -> float:
        """The height I really command to get the tip to arm point a: the sag comes on top."""
        return self.gravity.compensate(self.kin, a[0], a[1], a[2], pitch) if self.gravity else float(a[2])

    def _reachable(self, a, pitch: float, margin: float = 0.0) -> bool:
        """Can the arm take the command for arm-frame point a at this pitch? Near full
        stretch the few mm added for the sag can be what puts it out of reach, and the
        firmware does nothing sensible with a point it can't solve."""
        return self.kin.reachable(a[0], a[1], a[2], pitch, margin) and (
            self.gravity is None or self.kin.reachable(a[0], a[1], self._lifted_z(a, pitch), pitch, margin))

    def pitch_for(self, p) -> float:
        a = self._arm_point(np.asarray(p, float))
        for pitch in pitch_candidates(self.preferred_pitch, self.min_pitch, self.max_pitch):
            if self._reachable(a, pitch, margin=0.05):
                return pitch
        raise Unreachable(f"board point {tuple(np.round(p[:3], 1))} is out of reach")

    def _approach_ok(self, t: np.ndarray, pitch: float, margin: float) -> bool:
        for q in (t, t + [0.0, 0.0, self.approach_style.hover]):
            a = self._arm_point(q)
            j = self.kin.ik(a[0], a[1], self._lifted_z(a, pitch), pitch)
            if j is None or not self.kin.within_limits(j, margin) or j["elbow"] < self.approach_style.min_elbow:
                return False
        try:
            pre = self.approach_joints(t, pitch)[0]
        except Unreachable:
            return False
        return self.kin.within_limits(pre, margin=0.0)

    def approach_pitch(self, target, margin: float = 0.05) -> float:
        """Pitch closest to straight down that works for the whole final approach.

        Found to 0.1 degree by bisection rather than in coarse steps, so the pitch (and
        with it the arm's error) changes smoothly across the board."""
        t = np.asarray(target, float)
        step = math.radians(2)
        prev = None
        for p in pitch_candidates(self.preferred_pitch, self.min_pitch, self.max_pitch, step):
            if self._approach_ok(t, p, margin):
                if prev is None:
                    return p
                good, bad = p, prev
                while abs(good - bad) > math.radians(0.1):
                    mid = 0.5 * (good + bad)
                    if self._approach_ok(t, mid, margin):
                        good = mid
                    else:
                        bad = mid
                return good
            prev = p
        raise Unreachable(f"no pitch reaches board point {tuple(np.round(t[:3], 1))} and its approach")

    def nearest_pitch(self, a: np.ndarray, pitch: float, margin: float = 0.0) -> float | None:
        """Reachable pitch closest to the one asked for (arm-frame point)."""
        step = math.radians(1)
        for k in range(0, 91):
            for cand in (pitch - k * step, pitch + k * step):
                if self.min_pitch - 1e-9 <= cand <= self.max_pitch + 1e-9 and \
                        self._reachable(a, cand, margin):
                    return cand
        return None

    def firmware_command(self, p, pitch: float) -> tuple[float, float, float]:
        """Firmware-frame target for board point p at this pitch (correction, mount,
        gravity compensation and tool offset all applied)."""
        a = self._arm_point(np.asarray(p, float))
        return self.kin.firmware_target(a[0], a[1], self._lifted_z(a, pitch), pitch)

    def send(self, p, pitch: float, gripper: float | None = None, adapt: bool = False) -> None:
        a = self._arm_point(np.asarray(p, float))
        if not self._reachable(a, pitch):
            alt = self.nearest_pitch(a, pitch) if adapt else None
            if alt is None:
                raise Unreachable(f"board point {tuple(np.round(p[:3], 1))} at pitch {math.degrees(pitch):.0f}")
            pitch = alt
        fx, fy, fz = self.firmware_command(p, pitch)
        self._stream(fx, fy, fz, pitch, gripper)
        self.current = np.array([p[0], p[1], p[2], pitch], float)
        self.trail.append(self.current[:3].copy())
        for fn in self.on_send:
            fn(self.current, gripper)

    def _stream(self, fx: float, fy: float, fz: float, pitch: float, gripper: float | None = None) -> None:
        """One target to the driver, with the wrist roll on its way to self.roll at no
        more than roll_rate. The firmware would otherwise do any change at full speed."""
        if self._roll_now is None:
            self._roll_now = self.roll
        step = self.roll_rate / self.limits.rate_hz
        self._roll_now += min(step, max(-step, self.roll - self._roll_now))
        self.driver.move_to(fx, fy, fz, pitch, self._roll_now, gripper)

    def turn_wrist(self) -> None:
        """Finish turning the wrist to self.roll where I am. After power-on or a spell
        with the motors off it's somewhere else, and where the cup is depends on it."""
        while self._roll_now is not None and abs(self.roll - self._roll_now) > 1e-3:
            self._stream(*self.firmware_command(self.current[:3], float(self.current[3])), float(self.current[3]))

    # ------------------------------------------------------------------ joint-space legs
    def approach_joints(self, target, pitch: float) -> tuple[dict, dict]:
        """(pre, hover) firmware joint angles for the final approach to target."""
        t = np.asarray(target, float)
        hover = t + [0.0, 0.0, self.approach_style.hover]
        q_h = FW_KIN.ik(*self.firmware_command(hover, pitch), pitch)
        if q_h is None:
            raise Unreachable(f"hover above {tuple(np.round(t[:3], 1))}")
        d = self.approach_style.joint_delta
        q_pre = {j: q_h[j] - d for j in APPROACH_JOINTS}
        return q_pre, q_h

    def _board_of_joints(self, q: dict) -> tuple[np.ndarray, float]:
        """Board point (and pitch) that `send` would turn into these joints, near enough."""
        x, y, z, pitch = self.kin.fk(q["base"], q["shoulder"], q["elbow"], q["wrist"])
        a = np.array([x, y, z])
        if self.gravity is not None:
            a[2] -= self.gravity.sag(self.kin, a[0], a[1], a[2], pitch)
        b = self.mount.arm_to_board(a)
        if self.correction is not None:
            b = b - self.correction(b)
        return b, pitch

    def joint_leg(self, q_from: dict, q_to: dict, speed: float | None = None) -> None:
        """Interpolate in joint space and stream it as firmware Cartesian targets (the
        firmware's IK turns each one back into the same joints)."""
        start, _ = self._board_of_joints(q_from)
        end, _ = self._board_of_joints(q_to)
        dist = max(float(np.linalg.norm(end - start)), 1.0)
        lam = trapezoid_profile(dist, speed or self.limits.v_descend * 2, self.limits.a_max, self.limits.rate_hz)
        for s in lam:
            q = {j: q_from[j] + s * (q_to[j] - q_from[j]) for j in APPROACH_JOINTS}
            fx, fy, fz, fp = FW_KIN.fk(q["base"], q["shoulder"], q["elbow"], q["wrist"])
            self._stream(fx, fy, fz, fp)
            self.trail.append(self._board_of_joints(q)[0])
        b, pitch = self._board_of_joints(q_to)
        self.current = np.array([b[0], b[1], b[2], pitch])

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
        self._roll_now = float(fb.joints[4])
        self.trail.append(self.current[:3].copy())
        return self.current

    def recent_positions(self, seconds: float = 0.5) -> np.ndarray:
        """Board xyz of the commands I streamed in the last `seconds` of arm time (I
        stream at limits.rate_hz, so that's a count, whatever the clock), newest last.
        Empty before the first command."""
        n = max(1, int(round(seconds * self.limits.rate_hz)))
        recent = list(self.trail)[-n:]
        return np.array(recent, float).reshape(-1, 3)

    def _hold(self) -> None:
        """Stop, and remember where the arm actually stopped: that's short of my last
        command, and it's what the camera will see while I wait."""
        self.driver.hold()
        b = self.measured()
        self.trail.append(np.asarray(b, float))

    # ------------------------------------------------------------------ paths
    def _check_clear(self, path_xy: np.ndarray) -> None:
        if self.paused is not None and self.paused():
            # Asked to stop: hold where I am for as long as it takes.
            self._hold()
            self.log.append(("user pause", tuple(path_xy[-1])))
            while self.paused():
                self.driver.wait(0.1)
        if self.is_clear is None or self.is_clear(path_xy):
            return
        self._hold()
        self.log.append(("pause", tuple(path_xy[-1]), [tuple(np.round(b, 0)) for b in self.blocked_by]))
        while True:
            # Each look costs a camera frame on top of the wait, so I count wall time
            # too; the simulated arm's wait doesn't sleep, so I count waits as well.
            waited, t0 = 0.0, time.monotonic()
            while waited < self.pause_timeout and time.monotonic() - t0 < self.pause_timeout:
                self.driver.wait(0.1)
                waited += 0.1
                if self.is_clear(path_xy):
                    self.log.append(("resume", (waited,)))
                    return
            if self.on_blocked is None or self.on_blocked() is not True:
                raise SafetyPause("hand in the workspace")
            self.log.append(("blocked, told to carry on", tuple(path_xy[-1])))
            if self.is_clear(path_xy):
                return

    def line(self, goal, pitch: float | None = None, speed: float | None = None, adapt: bool = False) -> None:
        """Straight line from the last command to goal (board frame), streamed.

        With adapt, waypoints that can't hold the interpolated pitch take the nearest
        pitch that works (fine in transit, never used for the final approach)."""
        if self.current is None:
            self.sync()
        self.turn_wrist()
        start = self.current
        g_pitch = self.pitch_for(goal) if pitch is None else pitch
        goal4 = np.array([goal[0], goal[1], goal[2], g_pitch], float)
        pts = segment(start, goal4, self.limits, v_max=speed)
        self._check_clear(np.array([start[:2], goal4[:2]]))
        for i, w in enumerate(pts):
            if (self.is_clear is not None or self.paused is not None) and i % 6 == 5:
                self._check_clear(np.array([w[:2], goal4[:2]]))
            self.send(w[:3], float(w[3]), adapt=adapt)
        self.log.append(("line", tuple(np.round(goal4, 2))))

    def pre_point(self, target, pitch: float) -> tuple[np.ndarray, float]:
        """Board point (and pitch) where the joint-space final leg starts."""
        return self._board_of_joints(self.approach_joints(target, pitch)[0])

    def move_to(self, target, final_pitch: float | None = None, descend: bool = True) -> float:
        """Rise to z_safe, travel, then do the standard final approach to target.

        Returns the pitch used at the target."""
        target = np.asarray(target, float)
        if self.current is None:
            self.sync()
        if self.current[2] < self.z_safe - 0.5:
            self.lift()
        if not descend:
            pitch = self.pitch_for(target) if final_pitch is None else final_pitch
            above = np.array([target[0], target[1], max(self.z_safe, target[2])])
            self.transit(above, self._transit_pitch(above, pitch))
            return pitch
        pitch = self.approach_pitch(target) if final_pitch is None else final_pitch
        q_pre, q_h = self.approach_joints(target, pitch)
        pre, pre_pitch = self._board_of_joints(q_pre)
        above = np.array([pre[0], pre[1], max(self.z_safe, pre[2])])
        self.transit(above, self._transit_pitch(above, pre_pitch))
        self.line(pre, pitch=pre_pitch, adapt=True)
        self.joint_leg(q_pre, q_h)
        self.line(target, pitch=pitch, speed=self.limits.v_descend)
        return pitch

    def transit(self, goal, pitch: float) -> None:
        """Travel at safe height to goal. A straight line is fine unless it passes over
        the base itself (dice tower on one side, far corner of the board on the other):
        the arm can't fold its tip over its own axis, so then I swing round the base,
        interpolating angle and radius, and keep at least `min_transit_radius` out."""
        if self.current is None:
            self.sync()
        goal = np.asarray(goal, float)
        a0 = self.mount.board_to_arm(self.current[:3])
        a1 = self.mount.board_to_arm(goal)
        if _segment_distance_to_origin(a0[:2], a1[:2]) >= self.min_transit_radius:
            self.line(goal, pitch=pitch, adapt=True)
            return
        th0, th1 = math.atan2(a0[1], a0[0]), math.atan2(a1[1], a1[0])
        r0, r1 = math.hypot(a0[0], a0[1]), math.hypot(a1[0], a1[1])
        # Interpolating the raw atan2 angles never crosses the +-pi cut behind the base,
        # so the swing goes round the front or the side, over the table.
        n = max(2, math.ceil(abs(th1 - th0) / math.radians(12)))
        via = []  # angle, radius, height and pitch every 12 degrees or so
        for i in range(n + 1):
            f = i / n
            th = th0 + f * (th1 - th0)
            r = r0 + f * (r1 - r0)
            z = a0[2] + f * (a1[2] - a0[2])
            if 0 < i < n:
                r = max(r, self.min_transit_radius)
            b = self._from_polar(th, r, z)
            via.append([th, r, z, float(self.current[3]) if i == 0 else pitch if i == n else self._transit_pitch(b, pitch)])
        self._swing(np.array(via))
        self.log.append(("swing", tuple(np.round(self.current, 2))))

    def _from_polar(self, th: float, r: float, z: float) -> np.ndarray:
        return self.mount.arm_to_board(np.array([r * math.cos(th), r * math.sin(th), z]))

    def _swing(self, via: np.ndarray) -> None:
        """Stream (angle, radius, height, pitch) points round the base as one move, with
        one start and one stop, so that whatever hangs from the cup isn't shaken at
        every corner."""
        self.turn_wrist()
        d = np.diff(via, axis=0)
        mean_r = (via[1:, 1] + via[:-1, 1]) / 2
        along = np.sqrt((mean_r * d[:, 0]) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
        # Close in, a modest tip speed is a fast turn of the base, and the rest of the arm
        # comes round with it. So there it's the turning that sets the pace.
        along = np.maximum(along, np.abs(d[:, 0]) / self.swing_rate * self.limits.v_max)
        dist = np.concatenate([[0.0], np.cumsum(along)])
        at = trapezoid_profile(dist[-1], self.limits.v_max, self.limits.a_max, self.limits.rate_hz) * dist[-1]
        pts = np.column_stack([np.interp(at, dist, via[:, k]) for k in range(4)])
        board = np.array([self._from_polar(*q[:3]) for q in pts])
        for i, (p, q) in enumerate(zip(board, pts)):
            if i == 0 or ((self.is_clear is not None or self.paused is not None) and i % 6 == 5):
                self._check_clear(np.vstack([self.current[:2], board[i::5, :2], board[-1, :2]]))
            self.send(p, float(q[3]), adapt=True)

    def _transit_pitch(self, p, wanted: float) -> float:
        a = self._arm_point(np.asarray(p, float))
        if self._reachable(a, wanted, margin=0.03):
            return wanted
        alt = self.nearest_pitch(a, wanted, margin=0.03)
        return self.pitch_for(p) if alt is None else alt

    def lift(self, dz: float | None = None, speed: float | None = None) -> None:
        """Up to the safe height (never down to it: above the dice tower that would
        take the tool into the tower), or up by dz."""
        if self.current is None:
            self.sync()
        z = max(self.z_safe, float(self.current[2])) if dz is None else self.current[2] + dz
        goal = np.array([self.current[0], self.current[1], z])
        self.line(goal, pitch=self._transit_pitch(goal, float(self.current[3])),
                  speed=speed or self.limits.v_descend * 3, adapt=True)

    def park(self) -> None:
        self.move_to(self.park_point, descend=False)
        self.line(self.park_point, adapt=True)
