"""Run a list of transfers with checks after every step.

For each transfer:
  1. ask perception where the source checker really is (people don't put checkers
     back exactly on the slot) and pick it there;
  2. if the vacuum says no seal, look again and retry;
  3. place it on the destination slot;
  4. if the vacuum couldn't say (no pressure sensor), ask the camera whether the checker
     came along (`confirm`), and go back for it if it didn't;
  5. look at where it landed; if it is off by more than `place_tol`, pick it up at
     the observed spot and put it down again.
Anything still wrong after `max_attempts` raises ManipulationError and the game manager
asks the human to fix it by hand.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..rig.geometry import Slot
from .planner import Transfer
from .primitives import ManipulationError, Manipulator

# observe(slot, color) -> where the top of the checker that belongs in `slot` is (board x, y,
# z), or None
SlotObserver = Callable[[Slot, object], "np.ndarray | None"]
# adjust(transfer, target_xy, picked_xy) -> where to actually put it down
PlaceAdjust = Callable[[Transfer, np.ndarray, "np.ndarray | None"], np.ndarray]
# confirm(transfer, picked, placed_xy, was_seen) -> did it come along? None if that can't be
# seen. picked is x, y and the height of the top; was_seen: did I see the checker there before
# I went for it, or just reach for its slot?
Confirm = Callable[[Transfer, np.ndarray, np.ndarray, bool], "bool | None"]


def clear_of(xy, obstacles, cd: float, gap: float = 0.6, max_shift: float = 3.0, exclude=None) -> np.ndarray:
    """Shift a placement target away from checkers that already crowd it.

    Checkers in a row on a point touch, so a neighbour left 3 mm off its slot (people
    do that) takes 3 mm of the next slot. I'd rather put mine 3 mm off too than land
    on its rim. Never moves more than `max_shift` from where I was asked."""
    xy = np.asarray(xy, float)
    goal = xy.copy()
    for _ in range(6):
        moved = False
        for o in obstacles:
            o = np.asarray(o, float)
            if exclude is not None and np.linalg.norm(o - exclude) < 2.0:
                continue
            v = goal - o
            d = float(np.linalg.norm(v))
            if 1e-6 < d < cd + gap and d > 0.5 * cd:
                goal = o + v / d * (cd + gap)
                moved = True
        off = goal - xy
        n = float(np.linalg.norm(off))
        if n > max_shift:
            goal = xy + off / n * max_shift
        if not moved:
            break
    return goal



@dataclass
class TransferResult:
    transfer: Transfer
    attempts: int = 0
    corrections: int = 0
    final_error: float = float("nan")
    target_xy: np.ndarray | None = None  # where I aimed to put it down
    notes: list[str] = field(default_factory=list)
    ok: bool = False  # picked, placed and (if checked) within tolerance
    seconds: float = 0.0


class Executor:
    def __init__(self, manip: Manipulator, observe: SlotObserver | None = None, place_tol: float = 3.0,
                 max_attempts: int = 3, verify_every: bool = True, place_adjust: PlaceAdjust | None = None,
                 clock=time.monotonic, confirm: Confirm | None = None):
        self.m = manip
        self.confirm = confirm
        self.clock = clock
        self.observe = observe
        self.place_adjust = place_adjust
        self.place_tol = place_tol
        self.max_attempts = max_attempts
        # Every transfer I started, the failed one included, for the session metrics.
        self.results: list[TransferResult] = []
        self.verify_every = verify_every

    def _heights(self, z: float) -> list[float]:
        """Where to try for a checker whose top should be at z, first try first.

        A cup that came up empty most likely didn't reach, so the second try goes half
        the bellows' travel deeper. After that, maybe the stack is a checker lower than
        the game record says. (One higher doesn't need a try: the cup meets it early,
        presses harder than I'd like, and seals.)"""
        ct = self.m.geom.ct
        deeper = z - min(self.m.h.travel / 2, ct / 2)
        return [z, deeper, z - ct if z - ct > ct - 0.5 else deeper]

    def _pick_from(self, slot: Slot, color, first: int = 1) -> tuple[bool | None, int, np.ndarray | None, bool]:
        """Pick at the observed spot, from try number `first` on. Returns what pick()
        said (True, or None for "can't tell"), the try it took, where its top should have
        been, and whether I'd seen it there; or False."""
        pose = self.m.geom.pose(slot)
        for attempt in range(first, self.max_attempts + 1):
            seen = self.observe(slot, color) if self.observe is not None else None
            top = np.array([pose.x, pose.y, pose.z]) if seen is None else np.asarray(seen, float)
            heights = self._heights(float(top[2]))
            ok = self.m.pick(top[:2], heights[(attempt - 1) % len(heights)])
            if ok is not False:
                return ok, attempt, top, seen is not None
        return False, self.max_attempts, None, False

    def run_one(self, t: Transfer) -> TransferResult:
        res = TransferResult(t)
        self.results.append(res)
        t0 = self.clock()
        try:
            self._run_one(t, res)
        finally:
            res.seconds = self.clock() - t0
        return res

    def _run_one(self, t: Transfer, res: TransferResult) -> None:
        dst = self.m.geom.pose(t.dst)
        target: np.ndarray | None = None
        attempt = 0
        while True:
            ok, attempt, picked, was_seen = self._pick_from(t.src, t.color, attempt + 1)
            res.attempts = attempt
            if ok is False:
                raise ManipulationError(f"could not pick up the checker for {t}")
            if target is None:  # once only: the adjuster remembers what it has placed
                target = dst.xy()
                if self.place_adjust is not None:
                    target = np.asarray(self.place_adjust(t, target, picked[:2]), float)
            self.m.place(target, dst.z)
            if ok is None and self.confirm is not None and self.confirm(t, picked, target, was_seen) is False:
                res.notes.append(f"came up empty on try {attempt}")
                if attempt >= self.max_attempts:
                    raise ManipulationError(f"could not pick up the checker for {t}")
                continue
            break
        res.target_xy = target
        if self.observe is None or not self.verify_every:
            res.ok = True
            return
        for _ in range(self.max_attempts):
            seen = self.observe(t.dst, t.color)
            if seen is None:
                res.notes.append("lost sight of the placed checker")
                raise ManipulationError(f"placed checker not found after {t}")
            err = float(np.linalg.norm(np.asarray(seen)[:2] - target))
            res.final_error = err
            if err <= self.place_tol:
                res.ok = True
                return
            # Nudge: pick it up where it is and put it down again.
            res.corrections += 1
            if self.m.pick(seen[:2], dst.z) is False:
                continue
            self.m.place(target, dst.z)
        raise ManipulationError(f"checker for {t} still {res.final_error:.1f} mm off")

    def run(self, transfers: list[Transfer], park: bool = True) -> list[TransferResult]:
        out = [self.run_one(t) for t in transfers]
        if park:
            self.m.park()
        return out
