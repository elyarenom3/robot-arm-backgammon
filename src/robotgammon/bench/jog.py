"""Driving the cup around by typing, for measuring things and trying picks.

Positions are where the cup's lip is, in the arm's own frame: x forward from the base, y to
the arm's left, z up from the shoulder pivot (so the board is somewhere around -176). No
calibration and no sag model in here: a height I read off at this prompt is the height that
goes into configs/local.yaml.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..arm.controller import APPROACH_JOINTS, FW_KIN, ArmController
from ..arm.driver import ArmDriver
from ..arm.kinematics import LIMITS
from ..arm.motion import trapezoid_profile
from ..arm.vacuum import Vacuum
from ..rig.config import RigConfig
from ..rig.frames import MountTransform

HELP = """\
  x+10  y-5  z-2        move that many mm (80 at most)
  go 250 0 -150         to x y z;  go 250 0 -100 90  sets the tilt on the way
  pitch 90              tilt on the spot: 90 is straight down, less leans out, more leans back
  feel                  enter: 0.5 mm down, u: 0.5 mm up, anything else stops
  g   d                 grip, drop
  jaw 3.14              the moving jaw: 3.14 shut, 1.08 wide open
  p                     where I sent the cup, and where the arm thinks it is
  limp   stiff          motors off and on
  home   speed 80   q   power-on pose, mm/s, quit (suction off)"""

MAX_STEP = 80.0
SWING = math.radians(40)  # rad/s, for the tilt
BLOCKED = 12.0  # mm the arm may lag above where I'm sending it before I call that a collision


class Refused(Exception):
    """A command I won't do, with the reason."""


@dataclass
class Jog:
    ctl: ArmController
    vac: Vacuum
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    speed: float = 80.0
    limp: bool = field(default=False, init=False)

    @staticmethod
    def make(cfg: RigConfig, drv: ArmDriver, vac: Vacuum, gripper: float | None = None, **kw) -> Jog:
        ctl = ArmController.from_config(cfg, drv, mount=MountTransform(np.zeros(2), 0.0, 0.0))
        if gripper is not None:
            drv.gripper = _jaw(gripper)
        return Jog(ctl, vac, **kw)

    # ------------------------------------------------------------------ the prompt
    def run(self) -> None:
        self.say("? for help, q to quit")
        while True:
            try:
                line = self.ask("jog> ")
            except (EOFError, KeyboardInterrupt):
                self.say("")
                return
            try:
                if not self.do(line):
                    return
            except Refused as e:
                self.say(f"  {e}")
            except KeyboardInterrupt:
                self.say("\n  stopped")
                self.ctl.current = None
            except TimeoutError:
                self.say("  the arm didn't answer. Is it still on?")
                self.ctl.current = None

    def do(self, line: str) -> bool:
        """One command. False means quit."""
        words = line.strip().lower().split()
        if not words:
            return True
        cmd, args = words[0], words[1:]
        step = re.fullmatch(r"([xyz])\s*([+-]\s*\d+(?:\.\d*)?|[+-]\s*\.\d+)", " ".join(words))
        if step:
            self._step("xyz".index(step.group(1)), float(step.group(2).replace(" ", "")))
        elif cmd in ("q", "quit", "exit"):
            return False
        elif cmd in ("?", "h", "help"):
            self.say(HELP)
        elif cmd == "go":
            v = _numbers(args, (3, 4), "go x y z, or go x y z tilt")
            self.go(v[:3], v[3] if len(v) == 4 else None)
        elif cmd == "pitch":
            self.go(None, _numbers(args, (1,), "pitch 90")[0])
        elif cmd == "jaw":
            self._motors()
            self.ctl.driver.jaw(_jaw(_numbers(args, (1,), "jaw 3.14")[0]))
        elif cmd == "speed":
            v = _numbers(args, (1,), "speed 80")[0]
            if not 2 <= v <= 150:
                raise Refused("between 2 and 150 mm/s")
            self.speed = v
        elif cmd == "g":
            self.vac.grip()
            self.say("  gripping")
        elif cmd == "d":
            self.vac.release()
            self.say("  dropped")
        elif cmd == "p":
            self._print()
        elif cmd == "feel":
            self.feel()
        elif cmd == "home":
            self._motors()
            self.ctl.driver.home()
            self.ctl.driver.wait_until_still()
            self.ctl.current = None
            self._print()
        elif cmd == "limp":
            self._limp()
        elif cmd == "stiff":
            self._stiff()
        else:
            raise Refused(f"I don't know {line.strip()!r}. ? shows what I do know")
        return True

    # ------------------------------------------------------------------ moving
    @property
    def lean(self) -> float:
        return self.ctl.cup_lean

    def _motors(self) -> None:
        if self.limp:
            raise Refused("the motors are off: hold the arm and type stiff first")

    def _here(self) -> np.ndarray:
        """Where I last sent the cup (or where the arm says it is, if I haven't yet)."""
        self._motors()
        if self.ctl.current is None:
            self.ctl.sync()
        return self.ctl.current

    def _step(self, axis: int, mm: float) -> None:
        if abs(mm) > MAX_STEP:
            raise Refused(f"{MAX_STEP:g} mm at most in one go")
        goal = self._here()[:3].copy()
        goal[axis] += mm
        self.go(goal)

    def go(self, xyz=None, tilt: float | None = None, speed: float | None = None, quiet: bool = False) -> None:
        """Move the cup to xyz (default: stay) with the cup at `tilt` degrees (default: as it is)."""
        here = self._here().copy()
        goal = np.append(here[:3] if xyz is None else np.asarray(xyz, float), here[3])
        if tilt is not None:
            goal[3] = math.radians(tilt) - self.lean
        self._can_reach(goal)
        path = self._path(here, goal, speed or self.speed)
        self.ctl.turn_wrist()  # the cup's off to one side until the wrist is round
        self._follow(path, goal)
        if not quiet:
            self._print(measured=False)

    def _can_reach(self, g: np.ndarray) -> None:
        kin = self.ctl.kin
        if kin.reachable(g[0], g[1], g[2], g[3], 0.01):
            return
        other = self.ctl.nearest_pitch(g[:3], g[3], 0.01)
        where = f"{g[0]:g} {g[1]:g} {g[2]:g}"
        if other is None:
            raise Refused(f"I can't reach {where} at any tilt. Try about 20 mm nearer the middle")
        t = math.degrees(other + self.lean)
        t = math.ceil(t) if other > g[3] else math.floor(t)  # rounding mustn't put it out of reach again
        raise Refused(f"I can't reach {where} at {math.degrees(g[3] + self.lean):.0f} degrees, but I can at {t}: go {where} {t}")

    def _path(self, a: np.ndarray, b: np.ndarray, speed: float) -> list[dict]:
        """Firmware joint angles along the way: a straight line if the arm can follow one,
        else whatever way the joints go directly, as long as that doesn't dip."""
        kin, lim = self.ctl.kin, self.ctl.limits
        if b[2] < a[2] - 1.0:
            speed = min(speed, 40.0)
        # The tilt gets its time too: on its own it's no distance at all.
        length = max(float(np.linalg.norm(b[:3] - a[:3])), abs(b[3] - a[3]) / SWING * speed, 0.5)
        lam = trapezoid_profile(length, speed, lim.a_max, lim.rate_hz)
        line = [kin.ik(*(a + s * (b - a))) for s in lam]
        if all(q is not None and kin.within_limits(q, 0.0) for q in line) and _smooth(line):
            return line
        q0, q1 = kin.ik(*a), kin.ik(*b)
        if q0 is None:
            raise Refused("I can't tell how to get there from here. Type home first")
        turn = max(abs(q1[j] - q0[j]) for j in APPROACH_JOINTS)
        lam = trapezoid_profile(max(length, turn / SWING * speed), speed, lim.a_max, lim.rate_hz)
        swing = [{j: q0[j] + s * (q1[j] - q0[j]) for j in APPROACH_JOINTS} for s in lam]
        low = min(kin.fk(**q)[2] for q in swing)
        if low < min(a[2], b[2]) - 5.0:
            raise Refused("on the way there the cup would dip lower than that. Go higher first (z+50), or type home")
        return swing

    def _follow(self, path: list[dict], goal: np.ndarray) -> None:
        ctl, drv = self.ctl, self.ctl.driver
        down = ctl.kin.fk(**path[-1])[2] < ctl.current[2] - 1.0
        lag0 = self._lag(ctl.current[2]) if down else 0.0
        for i, q in enumerate(path):
            fx, fy, fz, fp = FW_KIN.fk(**q)
            ctl._stream(fx, fy, fz, fp)
            ctl.current = np.array(ctl.kin.fk(**q))
            # Pushing down on something, the arm falls behind where I'm sending it.
            if down and i % 8 == 7 and self._lag(ctl.current[2]) - lag0 > BLOCKED:
                drv.hold()
                ctl.sync()
                raise Refused(f"! something's in the way: I stopped at z = {ctl.current[2]:.1f}")
        ctl.current = goal.copy()

    def _lag(self, sent_z: float) -> float:
        return float(self.ctl.measured()[2]) - float(sent_z)

    def feel(self) -> None:
        here = self._here()
        self.say(f"  z = {here[2]:.1f}. Enter: 0.5 mm down, u: up, s: stop")
        while True:
            key = self.ask("feel> ").strip().lower()
            if key not in ("", "u"):
                break
            goal = self.ctl.current[:3] + [0.0, 0.0, 0.5 if key == "u" else -0.5]
            self.go(goal, speed=self.ctl.limits.v_descend, quiet=True)
            self.say(f"  z = {self.ctl.current[2]:.1f}")
        self.say(f"  stopped at z = {self.ctl.current[2]:.1f}")

    # ------------------------------------------------------------------ the rest
    def _print(self, measured: bool = True) -> None:
        c = self._here()
        self.say(f"  sent to      x {c[0]:7.1f}  y {c[1]:7.1f}  z {c[2]:7.1f}  tilt {math.degrees(c[3] + self.lean):.0f}")
        if not measured:
            return
        m, fb = self.ctl.measured(), self.ctl.driver.feedback()
        self.say(f"  the arm says x {m[0]:7.1f}  y {m[1]:7.1f}  z {m[2]:7.1f}  tilt {math.degrees(fb.pitch + self.lean):.0f}  "
                 f"twist {math.degrees(fb.joints[4]):.0f}  jaw {fb.joints[5]:.2f}")
        if abs(fb.joints[4] - self.ctl.tool_roll) > math.radians(5):
            self.say(f"  (that's for the wrist turned to {math.degrees(self.ctl.tool_roll):.0f}, which it does before it moves)")

    def _limp(self) -> None:
        if self.limp:
            return
        if self.ask("  The arm folds itself up first, then lets go. Keep your hands clear until it stops, then hold it\n"
                    "  under the forearm. Enter to carry on, anything else to leave it: ").strip():
            return
        self.ctl.driver.torque(False)
        self.limp, self.ctl.current = True, None
        self.say("  it's limp. Type stiff, holding it up, when you're done")

    def _stiff(self) -> None:
        self.ctl.driver.torque(True)
        self.limp, self.ctl.current = False, None
        self._print()


def _smooth(path: list[dict], most: float = math.radians(8)) -> bool:
    """No joint jumps between steps (the base does when a line passes close to it)."""
    return all(abs(q[j] - p[j]) < most for p, q in zip(path, path[1:]) for j in APPROACH_JOINTS)


def _numbers(args: list[str], counts: tuple[int, ...], usage: str) -> list[float]:
    try:
        v = [float(a) for a in args]
    except ValueError:
        v = []
    if len(v) not in counts or not all(math.isfinite(x) for x in v):
        raise Refused(f"like this: {usage}")
    return v


def _jaw(rad: float) -> float:
    lo, hi = LIMITS["gripper"]
    if not lo <= rad <= hi:
        raise Refused(f"the jaw goes from {lo:g} (wide open) to {hi:g} (shut)")
    return float(rad)
