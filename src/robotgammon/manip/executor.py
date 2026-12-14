"""Run a list of transfers with checks after every step.

For each transfer:
  1. ask perception where the source checker really is (people don't put checkers
     back exactly on the slot) and pick it there;
  2. if the vacuum says no seal, look again and retry;
  3. place it on the destination slot;
  4. look at where it landed; if it is off by more than `place_tol`, pick it up at
     the observed spot and put it down again.
Anything still wrong after `max_attempts` raises ManipulationError and the game manager
asks the human to fix it by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..rig.geometry import Slot
from .planner import Transfer
from .primitives import ManipulationError, Manipulator

# observe(slot, color) -> observed board xy of the checker that belongs in `slot`, or None
SlotObserver = Callable[[Slot, object], "np.ndarray | None"]


@dataclass
class TransferResult:
    transfer: Transfer
    attempts: int = 0
    corrections: int = 0
    final_error: float = float("nan")
    notes: list[str] = field(default_factory=list)


class Executor:
    def __init__(self, manip: Manipulator, observe: SlotObserver | None = None, place_tol: float = 3.0,
                 max_attempts: int = 3, verify_every: bool = True):
        self.m = manip
        self.observe = observe
        self.place_tol = place_tol
        self.max_attempts = max_attempts
        self.verify_every = verify_every

    def _pick_from(self, slot: Slot, color) -> tuple[bool, int]:
        geom = self.m.geom
        pose = geom.pose(slot)
        for attempt in range(1, self.max_attempts + 1):
            xy = pose.xy()
            if self.observe is not None:
                seen = self.observe(slot, color)
                if seen is not None:
                    xy = np.asarray(seen, float)
            ok = self.m.pick(xy, pose.z)
            if ok is not False:
                return True, attempt
        return False, self.max_attempts

    def run_one(self, t: Transfer) -> TransferResult:
        res = TransferResult(t)
        ok, attempts = self._pick_from(t.src, t.color)
        res.attempts = attempts
        if not ok:
            raise ManipulationError(f"could not pick up the checker for {t}")
        dst = self.m.geom.pose(t.dst)
        self.m.place_pose(dst)
        if self.observe is None or not self.verify_every:
            return res
        for _ in range(self.max_attempts):
            seen = self.observe(t.dst, t.color)
            if seen is None:
                res.notes.append("lost sight of the placed checker")
                raise ManipulationError(f"placed checker not found after {t}")
            err = float(np.linalg.norm(np.asarray(seen) - dst.xy()))
            res.final_error = err
            if err <= self.place_tol:
                return res
            # Nudge: pick it up where it is and put it down again.
            res.corrections += 1
            if self.m.pick(seen, dst.z) is False:
                continue
            self.m.place_pose(dst)
        raise ManipulationError(f"checker for {t} still {res.final_error:.1f} mm off")

    def run(self, transfers: list[Transfer], park: bool = True) -> list[TransferResult]:
        out = [self.run_one(t) for t in transfers]
        if park:
            self.m.park()
        return out
