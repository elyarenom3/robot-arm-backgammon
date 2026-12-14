"""Joint gain tuning with guard rails.

Stock gains are P=16, I=0 on every joint. Raising P shrinks the friction bands a lot,
but at P=80 the arm vibrates hard while moving even though it looks fine at rest, and
any I > 0 makes joints stick, break free and overshoot. So I cap P at 32, refuse I,
and ramp gains up in steps of 16 (jumping straight up has tripped the overcurrent
warning on the shoulder for others). Gains live in RAM: a restart resets them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .driver import ArmDriver

JOINT_IDS = {"base": 1, "shoulder": 2, "elbow": 3, "wrist": 4, "roll": 5, "gripper": 6}
STOCK_P = 16
SAFE_P_MAX = 32


@dataclass
class Gains:
    p: dict[str, int] = field(default_factory=lambda: {"base": 32, "shoulder": 32, "elbow": 32, "wrist": 24})


def apply_gains(driver: ArmDriver, gains: Gains, current: dict[str, int] | None = None, allow_high: bool = False) -> dict[str, int]:
    cur = dict(current or {k: STOCK_P for k in JOINT_IDS})
    for joint, target in gains.p.items():
        if target > SAFE_P_MAX and not allow_high:
            raise ValueError(f"P={target} on {joint} is above {SAFE_P_MAX}; that made the arm vibrate")
        if target < 1:
            raise ValueError("P must be positive")
        p = cur.get(joint, STOCK_P)
        step = 16 if target > p else -16
        while p != target:
            p = min(target, p + step) if step > 0 else max(target, p + step)
            driver.set_pid(JOINT_IDS[joint], p, 0)
        cur[joint] = target
    return cur
