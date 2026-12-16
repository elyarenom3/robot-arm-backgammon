"""RoArm-M3 kinematics in the firmware's own conventions.

Firmware frame: x forward, +y to the arm's left, z = 0 at the shoulder pivot (about
126 mm above the base). Joint angles in radians: base, shoulder, elbow, wrist, roll.
"pitch" is the tool's angle in the world frame as the firmware reports it ("tit") and
as T:1041 expects it ("t"): pi/2 means pointing straight down.

Link constants are Waveshare's firmware values (RoArm-M3_config.h), as transcribed by
github.com/zbates1/roarm-m3: upper arm 236.82 x 30.00 (offset), forearm 144.49, wrist
to gripper tip 171.67 x 13.69. I re-derived the forward and inverse kinematics from
those numbers and check them against each other in the tests.

The firmware solves IK for *its* gripper tip. My suction cup sits somewhere else, so
`firmware_target` shifts my desired cup position into the point the firmware should
aim its virtual tip at for the same wrist pose.

The wrist roll. The gripper's tip is on the roll axis, which runs 13.69 mm to the base's
side of the pitch axis (tool pointing down), so the firmware can ignore the roll. My cup
isn't on that axis: it's on the outer face of the fixed jaw, and at roll 0 the jaws
open sideways, so there it would sit about 16 mm to one side of the arm's plane, where
nothing in here can aim it. A quarter turn of the wrist brings it into the plane, on the
far side of the gripper from the base (where it also reaches further). That's the roll I
work at (tool.roll_deg), and ToolModel describes the cup at that roll only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

L2A, L2B = 236.82, 30.00
L3A, L3B = 144.49, 0.0
L4A, L4B = 171.67, 13.69
L2, T2 = math.hypot(L2A, L2B), math.atan2(L2B, L2A)
L3, T3 = math.hypot(L3A, L3B), math.atan2(L3B, L3A)

LIMITS = {
    "base": (-math.pi, math.pi),
    "shoulder": (-math.pi / 2, math.pi / 2),
    "elbow": (0.0, math.pi),
    "wrist": (-math.pi / 2, math.pi / 2),
    "roll": (-math.pi, math.pi),
    "gripper": (1.08, 3.14),
}
JOINTS = ("base", "shoulder", "elbow", "wrist", "roll", "gripper")


@dataclass(frozen=True)
class ToolModel:
    """Tool tip offset from the wrist pitch axis, measured with the tool pointing down:
    `along` the tool (downwards) and `side` (towards the base)."""

    along: float = L4A
    side: float = L4B

    @property
    def length(self) -> float:
        return math.hypot(self.along, self.side)

    @property
    def angle(self) -> float:
        return math.atan2(self.side, self.along)

    def offset(self, pitch: float) -> tuple[float, float]:
        """(radial, z) of the tip relative to the wrist axis at this pitch."""
        a = pitch + self.angle
        return self.length * math.cos(a), -self.length * math.sin(a)


FIRMWARE_TOOL = ToolModel(L4A, L4B)


def pitch_candidates(preferred: float, minimum: float, maximum: float, step: float = math.radians(2)):
    """preferred, then alternately one step either side, within [minimum, maximum]."""
    yield preferred
    k = 1
    while preferred - k * step >= minimum - 1e-9 or preferred + k * step <= maximum + 1e-9:
        if preferred - k * step >= minimum - 1e-9:
            yield preferred - k * step
        if preferred + k * step <= maximum + 1e-9:
            yield preferred + k * step
        k += 1


class ArmKinematics:
    def __init__(self, tool: ToolModel | None = None):
        self.tool = tool or FIRMWARE_TOOL

    # ------------------------------------------------------------------ forward
    def wrist_point(self, shoulder: float, elbow: float) -> tuple[float, float]:
        """(radial, z) of the wrist axis in the arm's vertical plane."""
        r = L2 * math.sin(shoulder + T2) + L3 * math.sin(shoulder + elbow + T3)
        z = L2 * math.cos(shoulder + T2) + L3 * math.cos(shoulder + elbow + T3)
        return r, z

    def elbow_point(self, shoulder: float) -> tuple[float, float]:
        return L2 * math.sin(shoulder + T2), L2 * math.cos(shoulder + T2)

    def fk(self, base: float, shoulder: float, elbow: float, wrist: float, tool: ToolModel | None = None):
        """Tool tip (x, y, z) and pitch for given joint angles."""
        t = tool or self.tool
        pitch = shoulder + elbow + wrist - math.pi / 2
        rw, zw = self.wrist_point(shoulder, elbow)
        dr, dz = t.offset(pitch)
        r = rw + dr
        return r * math.cos(base), r * math.sin(base), zw + dz, pitch

    # ------------------------------------------------------------------ inverse
    def ik(self, x: float, y: float, z: float, pitch: float, tool: ToolModel | None = None) -> dict | None:
        """Joint angles that put the tool tip at (x, y, z) with this pitch, or None if
        the point is out of reach. Limits are not applied here (see `within_limits`)."""
        t = tool or self.tool
        dr, dz = t.offset(pitch)
        dist = math.hypot(x, y)
        base = math.atan2(y, x) if dist > 1e-9 else 0.0
        rw = dist - dr
        zw = z - dz
        if rw < 0:
            # Wrist behind the base axis: turn the base around instead.
            base = base + math.pi if base <= 0 else base - math.pi
            rw = -rw
        d2 = rw * rw + zw * zw
        d = math.sqrt(d2)
        c_psi = (L2 * L2 + d2 - L3 * L3) / (2 * L2 * d) if d > 1e-9 else 2.0
        c_om = (L3 * L3 + d2 - L2 * L2) / (2 * d * L3) if d > 1e-9 else 2.0
        if abs(c_psi) > 1 or abs(c_om) > 1:
            return None
        psi = math.acos(c_psi) + T2
        omega = math.acos(c_om)
        shoulder = math.pi / 2 - math.atan2(zw, rw) - psi
        elbow = psi + omega - T3
        wrist = pitch + math.pi / 2 - shoulder - elbow
        return {"base": base, "shoulder": shoulder, "elbow": elbow, "wrist": wrist}

    @staticmethod
    def within_limits(joints: dict, margin: float = 0.03) -> bool:
        for name, q in joints.items():
            lo, hi = LIMITS[name]
            if not lo + margin <= q <= hi - margin:
                return False
        return True

    def reachable(self, x: float, y: float, z: float, pitch: float, margin: float = 0.03) -> bool:
        j = self.ik(x, y, z, pitch)
        return j is not None and self.within_limits(j, margin)

    def choose_pitch(
        self,
        x: float,
        y: float,
        z: float,
        preferred: float = math.pi / 2,
        minimum: float = math.radians(30),
        step: float = math.radians(2),
        margin: float = 0.05,
        maximum: float | None = None,
    ) -> float | None:
        """Pitch closest to `preferred` (straight down) that reaches the point.

        Straight down is best for suction, but the far row is out of reach that way, so
        I tilt the tool out towards horizontal a couple of degrees at a time. Points very
        close to the base are the opposite problem (the arm can't fold that tight), and
        there leaning the tool back past vertical (up to `maximum`) moves the wrist out."""
        for p in pitch_candidates(preferred, minimum, maximum if maximum is not None else preferred, step):
            if self.reachable(x, y, z, p, margin):
                return p
        return None

    # ------------------------------------------------------------------ firmware targets
    def firmware_target(self, x: float, y: float, z: float, pitch: float) -> tuple[float, float, float]:
        """Point to send in T:1041 so the firmware's virtual tip pose puts my tool at (x, y, z)."""
        tr, tz = self.tool.offset(pitch)
        fr, fz = FIRMWARE_TOOL.offset(pitch)
        dist = math.hypot(x, y)
        ux, uy = (x / dist, y / dist) if dist > 1e-9 else (1.0, 0.0)
        dr = fr - tr
        return x + ux * dr, y + uy * dr, z + (fz - tz)

    def tool_from_firmware(self, fx: float, fy: float, fz: float, pitch: float) -> tuple[float, float, float]:
        tr, tz = self.tool.offset(pitch)
        fr, fzo = FIRMWARE_TOOL.offset(pitch)
        dist = math.hypot(fx, fy)
        ux, uy = (fx / dist, fy / dist) if dist > 1e-9 else (1.0, 0.0)
        dr = tr - fr
        return fx + ux * dr, fy + uy * dr, fz + (tz - fzo)

    # ------------------------------------------------------------------ statics
    def gravity_levers(self, shoulder: float, elbow: float, wrist: float) -> np.ndarray:
        """Horizontal lever arms (mm) of the elbow, wrist and tool tip about the shoulder.

        My gravity compensation fits sag as a linear function of these."""
        er, _ = self.elbow_point(shoulder)
        wr, _ = self.wrist_point(shoulder, elbow)
        pitch = shoulder + elbow + wrist - math.pi / 2
        dr, _ = self.tool.offset(pitch)
        return np.array([er, wr, wr + dr])
