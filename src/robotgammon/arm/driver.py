"""Arm drivers: the real RoArm-M3 and the interface the simulator also implements.

Drivers work in the firmware frame. Everything above them (calibration, motion,
primitives) talks in the board frame and converts on the way down.
"""

from __future__ import annotations

import abc
import math
import time

from .kinematics import ArmKinematics
from .protocol import (
    Feedback,
    cmd_feedback,
    cmd_home,
    cmd_jaw,
    cmd_joints,
    cmd_pid,
    cmd_reset_pid,
    cmd_torque,
    cmd_xyzt,
)
from .transport import Transport


class ArmDriver(abc.ABC):
    """Minimal set of things the higher layers need from an arm."""

    gripper: float = 3.14

    @abc.abstractmethod
    def move_to(self, x: float, y: float, z: float, pitch: float, roll: float = 0.0, gripper: float | None = None) -> None:
        """Set an immediate firmware-frame target for the (firmware) tool tip."""

    @abc.abstractmethod
    def feedback(self) -> Feedback: ...

    def set_pid(self, joint: int, p: int, i: int = 0) -> None:  # noqa: B027 - optional
        """Joint position gains (1 base .. 6 gripper)."""

    def torque(self, on: bool) -> None:  # noqa: B027 - optional
        """Motors on (holding wherever the arm is now) or off. The real arm folds itself
        back to its resting pose before it goes limp; I return once it has."""

    def jaw(self, rad: float) -> None:
        """Move the jaw and nothing else."""
        self.gripper = rad

    def home(self) -> None:  # noqa: B027 - optional
        """Go to the power-on pose."""

    def wait_until_still(self, timeout: float = 30.0, still_for: float = 0.6) -> None:  # noqa: B027 - optional
        """Until the arm answers and has stopped moving."""

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    def hold(self) -> None:
        """Freeze where the arm is now (used by the safety interlock)."""
        fb = self.feedback()
        self.move_to(fb.x, fb.y, fb.z, fb.pitch, fb.joints[4])


class RoArmM3(ArmDriver):
    def __init__(self, transport: Transport, rate_hz: float = 30.0):
        self.t = transport
        self.rate_hz = rate_hz
        self.kin = ArmKinematics()
        self._last_send = 0.0

    def move_to(self, x, y, z, pitch, roll=0.0, gripper=None) -> None:
        if gripper is not None:
            self.gripper = gripper
        # Each SDK call costs ~35-50 ms on stock firmware; I pace sends so the queue
        # never grows (a growing queue shows up as lag and then a lurch).
        dt = 1.0 / self.rate_hz - (time.monotonic() - self._last_send)
        if dt > 0:
            time.sleep(dt)
        self.t.send(cmd_xyzt(x, y, z, pitch, roll, self.gripper))
        self._last_send = time.monotonic()

    def feedback(self) -> Feedback:
        return Feedback.parse(self.t.query(cmd_feedback(), 1051))

    def set_pid(self, joint: int, p: int, i: int = 0) -> None:
        self.t.send(cmd_pid(joint, p, i))

    def reset_pid(self) -> None:
        self.t.send(cmd_reset_pid())

    def jaw(self, rad: float) -> None:
        self.gripper = rad
        self.t.send(cmd_jaw(rad))

    def torque(self, on: bool) -> None:
        if on:
            # The servos still have the goals from before they went limp, and would go
            # straight back to them. So first I make "here" the goal, slowly.
            j = self.feedback().joints
            self.t.send(cmd_joints(*j, spd=200, acc=5))
            time.sleep(0.2)
            self.t.send(cmd_torque(True))
            return
        self.t.send(cmd_torque(False))
        self.wait_until_still()

    def wait_until_still(self, timeout: float = 30.0, still_for: float = 0.6) -> None:
        """Until the arm answers again and has stopped moving."""
        deadline = time.monotonic() + timeout
        last, since = None, time.monotonic()
        while time.monotonic() < deadline:
            try:
                j = self.feedback().joints
            except TimeoutError:
                last = None
                continue
            if last is None or max(abs(a - b) for a, b in zip(j, last)) > 0.01:
                last, since = j, time.monotonic()
            elif time.monotonic() - since >= still_for:
                return
            time.sleep(0.1)

    def home(self) -> None:
        self.t.send(cmd_home())

    def close(self) -> None:
        self.t.close()


def wait_until_settled(driver: ArmDriver, target: tuple[float, float, float], tol_mm: float = 1.5,
                       timeout: float = 3.0, poll: float = 0.05) -> Feedback:
    """Poll feedback until the reported tip is within tol of the target (or time out)."""
    deadline = time.monotonic() + timeout
    fb = driver.feedback()
    while time.monotonic() < deadline:
        if math.dist((fb.x, fb.y, fb.z), target) <= tol_mm:
            break
        driver.wait(poll)
        fb = driver.feedback()
    return fb
