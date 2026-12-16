"""Where is the cup? Found by touching one dot with it from six directions.

The arm's joints tell me where its wrist is. While the cup's lip stays on a dot, everything
I do with the wrist is a swing round that dot, and only one position of the cup on the
gripper makes the six swings meet in one point. It comes out of a linear fit.

The cup is fixed to the side of the gripper, so when the wrist rolls it goes round the roll
axis. With `a` and `b` how far off that axis it is at roll 0 (to the base's side, and to
the arm's left),

    to the base's side of the pitch axis    side(roll)    = s0 + a cos(roll) - b sin(roll)
    to the left of the arm's plane          lateral(roll) = a sin(roll) + b cos(roll)

(s0 is the roll axis itself, 13.69 mm from the pitch axis by the drawings). Everything
else in this project aims the cup in the arm's own plane, so what I'm after is the roll at
which lateral is zero, and side there. Two of the six poses twist the gripper, because a
cup that's off to one side can't be told from a dot that is, until something turns.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..arm.kinematics import L4B, ArmKinematics, ToolModel

FAR = 90.0  # degrees of roll at which the cup is on the far side of the gripper


@dataclass(frozen=True)
class Pose:
    """One way of touching the dot: the tilt and the twist I'd like, in degrees."""

    tilt: float
    twist: float  # away from the working roll
    how: str


POSES = (
    Pose(90, 0, "the gripper pointing straight down"),
    Pose(70, 0, "the top of the gripper tipped back towards the base, about 20 degrees"),
    Pose(50, 0, "tipped back further, about 40 degrees"),
    Pose(105, 0, "tipped the other way, the top leaning 15 degrees away from the base"),
    Pose(90, -40, "straight down again, and the gripper twisted 40 degrees one way"),
    Pose(90, 40, "straight down, and twisted 40 degrees the other way"),
)


@dataclass
class ToolFit:
    down: float
    radial: float
    roll: float  # degrees, where the cup is in the arm's plane
    aside: float  # mm to the arm's left at the roll it was held at
    off_axis: float  # mm from the roll axis
    misses: np.ndarray  # mm, each pose from the dot
    tilt_range: float
    twist_range: float
    held_roll: float  # degrees, over the poses that weren't twisted on purpose

    @property
    def agree(self) -> float:
        return float(self.misses.mean())

    @property
    def worst(self) -> float:
        return float(self.misses.max())

    def problems(self, allow_roll: bool = False) -> list[str]:
        out = []
        n = int(self.misses.argmax()) + 1
        if self.agree > 1.0:
            out.append(f"the poses only agree to {self.agree:.1f} mm (it should be 1.0 or less). Pose {n} is the worst: the "
                       "tip slid off the dot, or the cup got squashed")
        elif self.worst > 2.0:
            out.append(f"pose {n} is {self.worst:.1f} mm off the others (2.0 at most): the tip slid off the dot, or the cup "
                       "got squashed")
        if self.tilt_range < 25:
            out.append(f"only {self.tilt_range:.0f} degrees between the most tilted poses, and I need 25 or more to tell "
                       "down from sideways")
        if abs(math.sin(math.radians(self.held_roll))) < math.sin(math.radians(50)) and not allow_roll:
            out.append(f"the gripper was turned to {self.held_roll:.0f} degrees, where the cup hangs {abs(self.aside):.0f} mm "
                       "to one side of the arm and can't be aimed. Twist it a quarter turn, until the cup is on the far "
                       "side of the gripper from the base (it should read about 90)")
        if not 120 < self.down < 260:
            out.append(f"{self.down:.0f} mm below the axis can't be right")
        return out


def fit_tool(joints: np.ndarray) -> ToolFit:
    """joints: (N, 5) base, shoulder, elbow, wrist, roll (rad) with the cup on the dot."""
    kin = ArmKinematics()
    q = np.asarray(joints, float)
    rows, rhs = [], []
    along1, side1 = ToolModel(1.0, 0.0), ToolModel(0.0, 1.0)
    for base, sh, el, wr, roll in q:
        pitch = sh + el + wr - math.pi / 2
        rw, zw = kin.wrist_point(sh, el)
        (ar, az), (sr, sz) = along1.offset(pitch), side1.offset(pitch)
        c, s, cr, snr = math.cos(base), math.sin(base), math.cos(roll), math.sin(roll)
        # The tip is linear in [down, s0, a, b]; minus the dot [X, Y, Z], it should be 0.
        rad = np.array([ar, sr, sr * cr, -sr * snr])
        lat = np.array([0.0, 0.0, snr, cr])
        rows += [np.concatenate([c * rad - s * lat, [-1, 0, 0]]), np.concatenate([s * rad + c * lat, [0, -1, 0]]),
                 np.array([az, sz, sz * cr, -sz * snr, 0, 0, -1.0])]
        rhs += [-c * rw, -s * rw, -zw]
    # What I know beforehand: the roll axis, to a millimetre (the arm's own drawings). And
    # faintly, that the cup isn't miles off it, in case nothing got twisted.
    prior = [(1, L4B, 1.0), (2, 0.0, 30.0), (3, 0.0, 30.0)]
    for i, mean, sd in prior:
        row = np.zeros(7)
        row[i] = 1.0 / sd
        rows.append(row)
        rhs.append(mean / sd)
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    down, s0, a, b = sol[:4]
    n = len(q)
    misses = np.linalg.norm((np.array(rows[: 3 * n]) @ sol - np.array(rhs[: 3 * n])).reshape(n, 3), axis=1)
    tilts = np.degrees(q[:, 1] + q[:, 2] + q[:, 3]) - 90.0
    rolls = np.degrees(q[:, 4])
    held = float(np.median(rolls))
    # Of the two rolls that put the cup in the arm's plane, the one it was held nearest.
    flat = math.degrees(math.atan2(-b, a))
    roll = min((flat + k * 180.0 for k in range(-2, 3)), key=lambda r: abs(r - held))
    twist = float(np.ptp(rolls))
    if twist < 25.0 or abs(roll - held) > 45.0:
        roll = held  # nothing to go by: take the way it was held to be right
    r, h = math.radians(roll), math.radians(held)
    return ToolFit(float(down), float(s0 + a * math.cos(r) - b * math.sin(r)), roll,
                   float(a * math.sin(h) + b * math.cos(h)), float(math.hypot(a, b)), misses,
                   float(np.ptp(tilts)), twist, held)


def report(f: ToolFit) -> list[str]:
    out = [f"tool.down = {f.down:.1f} mm (cup tip below the wrist pitch axis)",
           f"tool.radial = {f.radial:.1f} mm (sideways from it; + means towards the base)",
           f"tool.roll_deg = {f.roll:.0f} (how far round the wrist works, to keep the cup in line with the arm)",
           f"the poses agree to {f.agree:.2f} mm (worst {f.worst:.2f} mm), over {f.tilt_range:.0f} degrees of tilt"]
    if f.twist_range < 25.0:
        out.append("(nothing got twisted, so I can't tell whether the cup is a little to one side)")
    if not 5 < f.off_axis < 30:
        out.append(f"(it's {f.off_axis:.0f} mm from the gripper's middle; on the outside of the fixed jaw I'd expect about 15)")
    if math.sin(math.radians(f.roll)) < 0 and not f.problems():
        out.append("(the cup is on the base's side of the gripper. It works, but a half turn would reach further)")
    return out


# ---------------------------------------------------------------------- at the table
def steady_joints(drv, n: int = 8, still: float = math.radians(0.6), tries: int = 4) -> np.ndarray:
    """Base to roll, averaged over half a second or so of holding still."""
    for _ in range(tries):
        q = []
        for _ in range(n):
            q.append(drv.feedback().joints[:5])
            drv.wait(0.05)
        q = np.array(q)
        if np.ptp(q, axis=0).max() <= still:
            break
        print("   hold it still a moment...")
    return np.median(q, axis=0)


def live_prompt(drv, want: Pose, roll: float = FAR) -> None:
    """Show the tilt and the twist as they are until somebody presses enter."""
    done = threading.Event()

    def wait():
        try:
            input()
        finally:
            done.set()

    threading.Thread(target=wait, daemon=True).start()
    while not done.wait(0.15):
        try:
            fb = drv.feedback()
        except TimeoutError:
            continue
        print(f"\r   tilt {math.degrees(fb.pitch):4.0f} (want about {want.tilt:.0f})   twist {math.degrees(fb.joints[4]):4.0f} "
              f"(want about {roll + want.twist:.0f})   press enter when it's on the dot ", end="", flush=True)


def touch_the_dot(drv, prompt: Callable[[object, Pose], None] = live_prompt, poses=POSES) -> np.ndarray:
    out = []
    for i, pose in enumerate(poses, 1):
        print(f"{i}/{len(poses)}: touch the dot with {pose.how}")
        prompt(drv, pose)
        out.append(steady_joints(drv))
    return np.array(out)


def keep_record(f: ToolFit, calib_dir: str | Path) -> None:
    """So that the rig can notice when configs/local.yaml and the last measurement differ."""
    from ..rig.settings import TOOL_RECORD

    d = Path(calib_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / TOOL_RECORD).write_text(json.dumps({"down": round(f.down, 1), "radial": round(f.radial, 1),
                                             "roll_deg": round(f.roll), "agree_mm": round(f.agree, 2),
                                             "measured": time.strftime("%Y-%m-%d %H:%M")}, indent=1))


@dataclass
class Limp:
    """The motors off for a while, and back on whatever happens in between."""

    drv: object
    ask: Callable[[str], str] = input
    off: bool = field(default=False, init=False)

    def __enter__(self) -> Limp:
        self.ask("The motors go off when you press enter. The arm folds itself up first, which takes several\n"
                 "seconds: keep your hands clear until it stops moving. Then hold it under the forearm. ")
        self.drv.torque(False)
        self.off = True
        print("It's limp now.")
        return self

    def __exit__(self, kind, *_):
        if kind is KeyboardInterrupt:
            print("\nStopping. The motors are still off.")
        self.ask("Hold the arm up under the forearm and press enter: the motors come back on where it is. ")
        self.drv.torque(True)
        self.off = False
