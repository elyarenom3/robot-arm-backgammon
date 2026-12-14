"""A simulated RoArm-M3 that gets things wrong in the same ways the real one does.

Per joint I use a quasi-static servo model: the controller pushes with P * error,
gravity pushes with a load that grows with the horizontal lever arms, and static
friction holds the joint still until the net push exceeds it. A joint therefore stops
at the near edge of a friction band, and which edge depends on the direction it came
from. That is exactly why approaching every target from the same side helps, and the
simulator lets me test that claim instead of trusting it.

On top of that:
  * each encoder has a small zero offset (servo horns are never mounted perfectly), so
    the arm's own idea of where it is differs from where it really is;
  * the real suction cup is not exactly where my tool model says it is;
  * every settle has a little random scatter.
Feedback is computed the way the firmware does it: forward kinematics of the encoder
readings with the nominal tool, so it shows the sag but not the encoder offsets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .driver import ArmDriver
from .kinematics import FIRMWARE_TOOL, LIMITS, ArmKinematics, ToolModel
from .protocol import Feedback

ARM_JOINTS = ("base", "shoulder", "elbow", "wrist")


class ArmLimitError(RuntimeError):
    pass


@dataclass
class SimArmParams:
    # Half-width of the friction band at P=16, radians (1-3 degrees full band measured).
    friction: dict[str, float] = field(default_factory=lambda: {
        "base": math.radians(0.9), "shoulder": math.radians(0.8), "elbow": math.radians(0.9), "wrist": math.radians(1.0)})
    # Gravity load at P=16 as radians of deflection per 100 mm of lever.
    gravity: dict[str, float] = field(default_factory=lambda: {"shoulder": 0.0042, "elbow": 0.0040, "wrist": 0.0015})
    encoder_offset: dict[str, float] = field(default_factory=lambda: {
        "base": math.radians(0.35), "shoulder": math.radians(-0.25), "elbow": math.radians(0.3), "wrist": math.radians(0.2)})
    true_tool: ToolModel = field(default_factory=lambda: ToolModel(186.0 + 1.2, 13.69 - 0.8))
    scatter: float = 0.0004  # rad, per settle
    seed: int = 0

    @staticmethod
    def ideal(tool: ToolModel) -> SimArmParams:
        z = {k: 0.0 for k in ARM_JOINTS}
        return SimArmParams(dict(z), {"shoulder": 0.0, "elbow": 0.0, "wrist": 0.0}, dict(z), tool, 0.0)


class SimArm(ArmDriver):
    def __init__(self, params: SimArmParams | None = None, strict: bool = True):
        self.p = params or SimArmParams()
        self.rng = np.random.default_rng(self.p.seed)
        self.kin = ArmKinematics(FIRMWARE_TOOL)
        self.gains = {k: 16 for k in ("base", "shoulder", "elbow", "wrist", "roll", "gripper")}
        self.strict = strict
        self.torque_on = True
        self.clock = 0.0
        self.commands = 0
        # Encoder readings (what the firmware sees), start at the power-on pose.
        self.enc = {"base": 0.0, "shoulder": 0.0, "elbow": math.pi / 2, "wrist": 0.0}
        self.roll = 0.0
        self.gripper = 3.14
        self.last_target: dict[str, float] = dict(self.enc)
        # The world can stop the jaw short of where it was told to go (a die in it):
        # given the commanded angle it returns the angle the jaw really reaches.
        self.on_gripper = None

    # ------------------------------------------------------------------ physics
    def _gravity(self, q: dict[str, float]) -> dict[str, float]:
        """Gravity load (radians of push at P=16) on each joint, positive = downwards."""
        sh, el, wr = q["shoulder"], q["elbow"], q["wrist"]
        er, _ = self.kin.elbow_point(sh)
        wr_r, _ = self.kin.wrist_point(sh, el)
        pitch = sh + el + wr - math.pi / 2
        tip_dr, _ = self.p.true_tool.offset(pitch)
        g = self.p.gravity
        # Increasing shoulder or elbow angle swings the arm forwards and down, so a load
        # in front of the joint pushes the angle up; the wrist droops towards pitch-down.
        return {
            "base": 0.0,
            "shoulder": g["shoulder"] * (0.5 * er + 0.5 * wr_r + 0.6 * (wr_r + tip_dr)) / 100.0,
            "elbow": g["elbow"] * (0.5 * (wr_r - er) + 0.8 * (wr_r + tip_dr - er)) / 100.0,
            "wrist": g["wrist"] * tip_dr / 100.0,
        }

    def _settle(self, target: dict[str, float]) -> None:
        load = self._gravity(target)
        for j in ARM_JOINTS:
            scale = 16.0 / self.gains[j]
            f = self.p.friction[j] * scale
            tau = load[j] * scale
            q = self.enc[j]
            # Net push in "radians at this gain": controller error plus gravity load.
            push = (target[j] - q) + tau
            if abs(push) <= f:
                continue  # stiction holds
            q_new = target[j] + tau - math.copysign(f, push)
            self.enc[j] = q_new + self.rng.normal(0, self.p.scatter)
        self.last_target = target

    # ------------------------------------------------------------------ driver API
    def move_to(self, x, y, z, pitch, roll=0.0, gripper=None) -> None:
        self.commands += 1
        self.roll = roll
        if not self.torque_on:
            return
        j = self.kin.ik(x, y, z, pitch)
        if j is None or not self.kin.within_limits(j, margin=0.0):
            if self.strict:
                raise ArmLimitError(f"unreachable firmware target {(x, y, z, pitch)}")
            return
        self._settle(j)
        # The jaw moves after the arm has got there, so what it closes on is what's
        # at the new pose.
        if gripper is not None:
            self.gripper = self.on_gripper(gripper) if self.on_gripper is not None else gripper
        self.clock += 1 / 30

    def feedback(self) -> Feedback:
        x, y, z, pitch = self.kin.fk(**self.enc)
        loads = tuple(abs(v) * 1000 for v in self._gravity(self.enc).values()) + (0.0, 0.0)
        joints = (self.enc["base"], self.enc["shoulder"], self.enc["elbow"], self.enc["wrist"], self.roll, self.gripper)
        return Feedback(x, y, z, pitch, joints, loads, 12.0, {})

    def set_pid(self, joint: int, p: int, i: int = 0) -> None:
        name = ("base", "shoulder", "elbow", "wrist", "roll", "gripper")[joint - 1]
        self.gains[name] = p

    def torque(self, on: bool) -> None:
        self.torque_on = on

    def home(self) -> None:
        self.move_to(*self.kin.fk(0.0, 0.0, math.pi / 2, 0.0))

    def wait(self, seconds: float) -> None:
        self.clock += seconds

    # ------------------------------------------------------------------ ground truth
    def true_joints(self) -> dict[str, float]:
        return {j: self.enc[j] + self.p.encoder_offset[j] for j in ARM_JOINTS}

    def true_tip(self) -> np.ndarray:
        """Where the real cup is, in the firmware frame."""
        q = self.true_joints()
        x, y, z, _ = self.kin.fk(q["base"], q["shoulder"], q["elbow"], q["wrist"], tool=self.p.true_tool)
        return np.array([x, y, z])

    def true_pitch(self) -> float:
        q = self.true_joints()
        return q["shoulder"] + q["elbow"] + q["wrist"] - math.pi / 2


def joint_limits_ok(j: dict[str, float]) -> bool:
    return all(LIMITS[k][0] <= v <= LIMITS[k][1] for k, v in j.items())
