"""Rolling the dice with a learned policy, and falling back to suction when it fumbles.

The task: pick a die out of the tray with the gripper's jaw and drop it into the
tower mouth. A policy (ACT or SmolVLA, trained on teleoperated demos with LeRobot)
looks at the camera and the arm's state 30 times a second and says where the arm and
jaw should go next.

It's a showcase, and nothing in the game is allowed to depend on it. So the policy
runs on a short leash:

  * every target it asks for is clamped into a box around the tray and the tower, and
    to the arm's normal speed limit; the hand interlock still applies;
  * it has 8 seconds to get the die in its jaw (the jaw stops short of shut when it
    closes on something, and the gripper servo's load goes up);
  * if it hasn't by then, or it drops the die, or asks for somewhere the arm can't
    reach, I open the jaw, back off, find the die with the camera and do it the
    scripted way with the suction cup.

Every attempt is logged, so the learned success rate and the fallback rate can be
reported separately (they'd better be, or the numbers mean nothing).

The catch with my hand as it is now: the suction cup hangs 15 to 20 mm past the jaw tips,
so on the real arm the jaw can't get far enough round a 19 mm die to hold it. With the cup
on, this is something for the simulator (where the jaw grips at the tool point).

State and action are the same six numbers, in the board frame:
    x, y, z (mm, tool point), pitch (rad), roll (rad), gripper (rad, 1.08 open .. 3.14 shut)
The state is what the arm reports; the action is where to go next.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..arm.controller import Unreachable

TASK = "pick up the die and drop it into the dice tower"
STATE_NAMES = ("x", "y", "z", "pitch", "roll", "gripper")
JAW_SHUT = 3.14
JAW_OPEN = 1.6  # wide enough round a 19 mm die without swinging into the tray wall


class DicePolicy(Protocol):
    def reset(self) -> None: ...

    def act(self, obs: dict) -> np.ndarray: ...


def arm_state(ctl) -> tuple[np.ndarray, object]:
    """The six state numbers from one feedback read, and the feedback itself."""
    fb = ctl.driver.feedback()
    tx, ty, tz = ctl.kin.tool_from_firmware(fb.x, fb.y, fb.z, fb.pitch)
    b = ctl.mount.arm_to_board([tx, ty, tz])
    return np.array([b[0], b[1], b[2], fb.pitch, fb.joints[4], fb.joints[5]], np.float32), fb


# ---------------------------------------------------------------------- scripted
class ScriptedJawPolicy:
    """The dice skill as hand-written waypoints, knowing exactly where the die is.

    It makes demonstrations in the simulator (the same idea as scripted demos in
    MuJoCo, on my own simulated table) and stands in for a trained policy in tests.
    `noise` jitters where it thinks the die is, so the demos aren't all identical.
    """

    def __init__(self, geom, die_size: float = 19.0, speed: float = 120.0, rate_hz: float = 30.0,
                 hover: float = 45.0, drop_above: float = 2.0, clearance: float = 15.0, noise: float = 0.0,
                 seed: int = 0, settle_tol: float = 8.0, settle_steps: int = 15):
        self.geom = geom
        self.die_size = die_size
        self.step = speed / rate_hz
        self.hover = hover
        self.drop_above = drop_above
        self.clearance = clearance
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.settle_tol = settle_tol
        # The arm stops a few mm short of some poses (its joints stick once the error is
        # small); half a second after my command got there, I call that arrived.
        self.settle_steps = settle_steps
        self.reset()

    def reset(self) -> None:
        self.plan: list[tuple[np.ndarray, int, float]] = []
        self.i = 0
        self.held_for = 0
        self.waited = 0
        self.last: np.ndarray | None = None

    def _make_plan(self, die_xy, state) -> None:
        xy = np.asarray(die_xy, float) + self.rng.normal(0, self.noise, 2) if self.noise else np.asarray(die_xy, float)
        m = self.geom.tower_mouth()
        grip_z = self.die_size * 0.55
        # Carried in the jaw the die hangs half its height below the tool point: cross
        # the tower with that clear of the rim, then go down into the funnel to let go.
        top = m.z + self.die_size / 2 + self.clearance
        drop = m.z + self.drop_above
        pitch, roll = math.pi / 2, float(state[4])  # the wrist stays turned the way it is

        def wp(x, y, z, g, hold=0, tol=None):
            return np.array([x, y, z, pitch, roll, g]), hold, tol or self.settle_tol

        self.plan = [
            wp(state[0], state[1], max(float(state[2]), self.hover), JAW_OPEN),
            wp(xy[0], xy[1], self.hover, JAW_OPEN),
            wp(xy[0], xy[1], grip_z, JAW_OPEN, hold=4, tol=2.0),  # the jaw has a few mm to spare, no more
            wp(xy[0], xy[1], grip_z, JAW_SHUT, hold=8),
            wp(xy[0], xy[1], top, JAW_SHUT),
            wp(m.x, m.y, top, JAW_SHUT),
            wp(m.x, m.y, drop, JAW_SHUT, hold=3),
            wp(m.x, m.y, drop, JAW_OPEN, hold=8),
        ]
        self.last = np.array([state[0], state[1], state[2], pitch, roll, state[5]], float)

    def act(self, obs: dict) -> np.ndarray:
        state = np.asarray(obs["observation.state"], float)
        if not self.plan:
            self._make_plan(obs["die_xy"], state)
        goal, hold, tol = self.plan[self.i]
        a = self.last.copy()
        d = goal[:3] - a[:3]
        n = float(np.linalg.norm(d))
        a[:3] = goal[:3] if n <= self.step else a[:3] + d / n * self.step
        a[3:] = goal[3:]
        self.last = a
        commanded = n <= self.step
        self.waited = self.waited + 1 if commanded else 0
        close = float(np.linalg.norm(state[:3] - goal[:3])) <= tol
        if commanded and (close or self.waited >= self.settle_steps * (3 if tol < self.settle_tol else 1)):
            self.held_for += 1
            if self.held_for > hold and self.i < len(self.plan) - 1:
                self.i += 1
                self.held_for = 0
                self.waited = 0
        return a.astype(np.float32)


# ---------------------------------------------------------------------- gating
@dataclass
class SkillAttempt:
    die_xy: tuple
    outcome: str  # tower, no_grasp, dropped, timeout, unsafe
    seconds: float
    steps: int
    grasped_at: float | None = None
    fallback: str = ""  # "", "ok" or "failed"


class GatedDiceRoller:
    """Drop-in for Manipulator.roll_dice that tries the learned policy first."""

    def __init__(self, manip, policy: DicePolicy, frames=None, locate=None, grasp_timeout: float = 8.0,
                 episode_timeout: float = 20.0, rate_hz: float | None = None, grip_margin: float = 0.12,
                 load_min: float | None = None, recorder=None, keep_failures: bool = False, task: str = TASK,
                 workspace: tuple | None = None, wall_clock: bool = True):
        self.m = manip
        self.policy = policy
        self.frames = frames  # () -> {"observation.images.<name>": HxWx3 uint8}, or None
        self.locate = locate  # () -> board xy of every die the camera sees, or None
        self.grasp_timeout = grasp_timeout
        self.episode_timeout = episode_timeout
        self.rate_hz = rate_hz or manip.ctl.limits.rate_hz
        self.grip_margin = grip_margin
        self.load_min = load_min
        self.recorder = recorder
        self.keep_failures = keep_failures
        self.task = task
        self.die_size = float(manip.geom.fixtures.get("die_size", 19.0))
        self.workspace = workspace or self._default_workspace()
        # On the real arm the 8 seconds are real seconds. In the simulator they're arm
        # seconds (30 commands each), however long the renderer takes per frame.
        self.wall_clock = wall_clock
        self.attempts: list[SkillAttempt] = []

    def _default_workspace(self) -> tuple:
        x0, y0, x1, y1 = self.m.geom.dice_tray()
        m = self.m.geom.tower_mouth()
        pad = 40.0
        return (min(x0, m.x) - pad, min(y0, m.y) - pad, 0.25 * self.die_size,
                max(x1, m.x) + pad, max(y1, m.y) + pad, m.z + 60.0)

    # ------------------------------------------------------------------ public
    def roll_dice(self, dice_xy: list) -> int:
        todo = [np.asarray(xy, float) for xy in dice_xy]
        n = 0
        while todo:
            xy = todo.pop(0)
            att = self._attempt(xy)
            self.attempts.append(att)
            if att.outcome == "tower":
                n += 1
                continue
            # The die may be anywhere now. Look again, take the one nearest where it was,
            # and leave the rest for the policy.
            target = xy
            if self.locate is not None:
                seen = [np.asarray(p, float) for p in self.locate() or []]
                if seen:
                    k = int(np.argmin([np.linalg.norm(p - xy) for p in seen]))
                    target = seen.pop(k)
                    todo = seen[: len(todo)]
            ok = self._fallback(target)
            att.fallback = "ok" if ok else "failed"
            n += int(ok)
        return n

    def summary(self) -> dict:
        a = self.attempts
        learned = [x for x in a if x.outcome == "tower"]
        return {
            "attempts": len(a),
            "learned_ok": len(learned),
            "learned_rate": len(learned) / len(a) if a else float("nan"),
            "fallbacks": sum(1 for x in a if x.fallback),
            "fallback_ok": sum(1 for x in a if x.fallback == "ok"),
            "outcomes": {k: sum(1 for x in a if x.outcome == k) for k in sorted({x.outcome for x in a})},
            "median_seconds_learned": float(np.median([x.seconds for x in learned])) if learned else float("nan"),
        }

    # ------------------------------------------------------------------ one try
    def _holding(self, fb, jaw_cmd: float) -> bool:
        """Told to shut, but stopped short: something's between the jaws."""
        if jaw_cmd < 2.5:
            return False
        stopped_short = fb.joints[5] <= min(jaw_cmd, self.m.ctl.jaw_hold) - self.grip_margin
        if self.load_min is not None and fb.loads:
            return stopped_short and abs(fb.load.get("gripper", 0.0)) >= self.load_min
        return stopped_short

    def _over_mouth(self, state) -> bool:
        m = self.m.geom.tower_mouth()
        return float(np.hypot(state[0] - m.x, state[1] - m.y)) < 20.0 and state[2] > m.z - 25.0

    def _safe(self, action: np.ndarray, ctl) -> np.ndarray:
        a = np.asarray(action, float).copy()
        x0, y0, z0, x1, y1, z1 = self.workspace
        a[0], a[1], a[2] = np.clip(a[0], x0, x1), np.clip(a[1], y0, y1), np.clip(a[2], z0, z1)
        cur = ctl.current[:3]
        step = ctl.limits.v_max / self.rate_hz
        d = a[:3] - cur
        n = float(np.linalg.norm(d))
        if n > step:
            a[:3] = cur + d / n * step
        a[3] = float(np.clip(a[3], ctl.min_pitch, ctl.max_pitch))
        # Near the top of its reach (over the tower) the arm can't keep the tool
        # straight down once the sag compensation is added: tilt it as little as works.
        a[3] = ctl._transit_pitch(a[:3], float(a[3]))
        a[5] = float(np.clip(a[5], 1.08, ctl.jaw_hold))
        return a

    def _attempt(self, xy: np.ndarray) -> SkillAttempt:
        ctl = self.m.ctl
        if ctl.current is None:
            ctl.sync()
        self.policy.reset()
        if self.recorder is not None:
            self.recorder.start(self.task)
        period = 1.0 / self.rate_hz
        t0 = time.monotonic()
        steps, grasped_at, was_holding = 0, None, False
        jaw_cmd = ctl.jaw_hold
        outcome = "timeout"
        state = None
        try:
            while True:
                elapsed = max(steps * period, time.monotonic() - t0 if self.wall_clock else 0.0)
                state, fb = arm_state(ctl)
                holding = self._holding(fb, jaw_cmd)
                if holding:
                    was_holding = True
                    if grasped_at is None:
                        grasped_at = elapsed
                elif was_holding:
                    # It was in the jaw and isn't now: let go over the mouth, or dropped.
                    outcome = "tower" if jaw_cmd < 2.5 and self._over_mouth(state) else "dropped"
                    break
                if grasped_at is None and elapsed > self.grasp_timeout:
                    outcome = "no_grasp"
                    break
                if elapsed > self.episode_timeout:
                    outcome = "timeout"
                    break
                obs = {"observation.state": state, "die_xy": xy}
                if self.frames is not None:
                    obs.update(self.frames())
                target = self._safe(self.policy.act(obs), ctl)
                if steps % 6 == 0:
                    ctl._check_clear(np.array([ctl.current[:2], target[:2]]))
                ctl.roll = float(target[4])
                ctl.send(target[:3], float(target[3]), gripper=float(target[5]), adapt=True)
                jaw_cmd = float(target[5])
                if self.recorder is not None:
                    self.recorder.add(state, target.astype(np.float32),
                                      {k: v for k, v in obs.items() if k.startswith("observation.images.")})
                steps += 1
        except Unreachable:
            outcome = "unsafe"
        seconds = max(steps * period, time.monotonic() - t0 if self.wall_clock else 0.0)
        if self.recorder is not None:
            self.recorder.end(keep=outcome == "tower" or self.keep_failures)
        if outcome != "tower":
            self._back_off(state, holding=was_holding and outcome in ("timeout", "unsafe"))
        else:
            self._shut_jaw()
            self.m.leave_tower()
        return SkillAttempt(tuple(np.round(xy, 1)), outcome, round(seconds, 2), steps,
                            None if grasped_at is None else round(grasped_at, 2))

    # ------------------------------------------------------------------ cleaning up
    def _shut_jaw(self) -> None:
        """The suction moves expect the jaw shut (the cup must be the lowest thing) and
        the wrist turned to where the cup's position was measured."""
        ctl = self.m.ctl
        ctl.roll = ctl.tool_roll
        ctl.send(ctl.current[:3], float(ctl.current[3]), gripper=ctl.jaw_hold, adapt=True)

    def _back_off(self, state, holding: bool) -> None:
        ctl = self.m.ctl
        if holding:
            # Still got it: put it back down in the middle of the tray rather than
            # dropping it wherever I happen to be.
            x0, y0, x1, y1 = self.m.geom.dice_tray()
            mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2, self.die_size * 0.6])
            try:
                ctl.move_to(mid)
            except Unreachable:
                pass
            ctl.send(ctl.current[:3], float(ctl.current[3]), gripper=JAW_OPEN, adapt=True)
        # Up first, then shut: shutting it down by the die would just pick the die up.
        m = self.m.geom.tower_mouth()
        if float(np.hypot(ctl.current[0] - m.x, ctl.current[1] - m.y)) < 70.0:
            self.m.leave_tower()
        else:
            ctl.lift()
        self._shut_jaw()

    def _fallback(self, xy) -> bool:
        for _ in range(2):
            ok = self.m.pick(xy, self.die_size)
            if ok is False:
                continue
            self.m.drop_in_tower()
            if ok is None and self.locate is not None:
                # The cup couldn't say whether it had the die, so look whether it's gone.
                self.m.park()
                left = [p for p in self.locate() or [] if np.hypot(p[0] - xy[0], p[1] - xy[1]) < 8.0]
                if left:
                    xy = np.asarray(left[0], float)
                    continue
            return True
        return False


def summary_text(name: str, roller: GatedDiceRoller) -> str:
    """The policy's own success rate and the fallback's, kept apart, with intervals."""
    from ..eval.stats import wilson_ci

    s = roller.summary()
    n = s["attempts"]
    p, lo, hi = wilson_ci(s["learned_ok"], n)
    total = s["learned_ok"] + s["fallback_ok"]
    rescued = f"{s['fallback_ok']}/{s['fallbacks']} rescued" if s["fallbacks"] else "never needed"
    return "\n".join([
        f"{name}: {n} trials",
        f"  policy alone:   {s['learned_ok']}/{n} = {100 * p:.0f}% (95% CI {100 * lo:.0f}-{100 * hi:.0f}%)",
        f"  fallback:       {rescued}",
        f"  die in tower:   {total}/{n} either way",
        f"  outcomes:       {s['outcomes']}",
        f"  median time when the policy did it: {s['median_seconds_learned']:.1f} s",
    ])


__all__ = ["JAW_OPEN", "JAW_SHUT", "STATE_NAMES", "TASK", "DicePolicy", "GatedDiceRoller", "ScriptedJawPolicy",
           "SkillAttempt", "arm_state", "summary_text"]
