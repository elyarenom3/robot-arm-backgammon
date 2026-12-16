"""Carrying a checker (the "puck") about, for the camera to see where the arm puts things.

The cup can't tell me whether it has the puck, so after every placement I look: is it where
I put it, still where it was, or somewhere else? Each of those means something different,
and a measurement only counts if I know both where the puck was when I picked it up and
where it landed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..manip.primitives import Manipulator
from ..rig.config import RigSetupError
from ..rig.geometry import BoardGeometry


class PuckLost(RigSetupError):
    """I can't find the puck, or can't pick it up. Says which, and what to try."""


class Puck:
    """observe(c) for the calibration: put the puck down at c and say where it landed."""

    def __init__(self, geom: BoardGeometry, manip: Manipulator, look: Callable[[], list], start_xy,
                 tries: int = 3, say: Callable[[str], None] = print):
        """look(): the checkers in view (perception Detections), with the arm parked."""
        self.geom = geom
        self.m = manip
        self.look = look
        self.tries = tries
        self.say = say
        self.xy = np.asarray(start_xy, float)  # where the puck is, as far as I know
        self.sure = False  # have I seen it there?
        self.picked_at: np.ndarray | None = None
        self.unseen = 0
        self.stats = {"placed": 0, "empty": 0, "slipped": 0, "unseen": 0}

    # ------------------------------------------------------------------ looking
    def _mine(self) -> list[np.ndarray]:
        return [np.array([d.x, d.y]) for d in self.look() if d.color is self.geom.robot_color]

    @staticmethod
    def _near(spots: list[np.ndarray], xy, radius: float) -> np.ndarray | None:
        d = [float(np.hypot(*(s - xy))) for s in spots]
        return spots[int(np.argmin(d))] if d and min(d) <= radius else None

    def find(self, looks: int = 5) -> np.ndarray:
        """See where the puck really is before I start."""
        for _ in range(looks):
            seen = self._near(self._mine(), self.xy, 1.5 * self.geom.cd)
            if seen is not None:
                self.xy, self.sure = seen, True
                return seen
        raise PuckLost(f"I can't see a {self.geom.robot_color.name.lower()} checker near {_at(self.xy)}. "
                       "Is it there, and is the light even?")

    def others(self) -> list[np.ndarray]:
        """Anything else on the board or in my tray that I'd drive the puck into."""
        return [np.array([d.x, d.y]) for d in self.look()
                if self.geom.locate(d.x, d.y)[0] in ("point", "bar", "off")
                and not (d.color is self.geom.robot_color and np.hypot(d.x - self.xy[0], d.y - self.xy[1]) < self.geom.cd)]

    # ------------------------------------------------------------------ one measurement
    def __call__(self, c) -> np.ndarray | None:
        goal = np.asarray(c, float)[:2]
        cd, top = self.geom.cd, self.geom.ct
        deeper = min(self.m.h.travel / 2, top / 2)
        for attempt in range(self.tries):
            # A cup that came up empty most likely didn't reach: press a bit further.
            got = self.m.pick(self.xy, top - (deeper if attempt else 0.0))
            if got is False:
                self.stats["empty"] += 1
                continue
            self.m.place(goal, top)
            self.m.park()
            spots = self._mine()
            there = self._near(spots, goal, 0.6 * cd)
            if there is not None and np.hypot(*(there - self.xy)) > 0.4 * cd:
                return self._landed(there)
            still = self._near(spots, self.xy, 0.4 * cd)
            if still is not None and np.hypot(*(goal - self.xy)) > cd:
                self.stats["empty"] += 1
                self.xy, self.sure = still, True
                continue
            if there is not None:  # put down about where it was before
                return self._landed(there)
            return self._elsewhere(spots, goal)
        raise PuckLost(f"I tried {self.tries} times and the checker is still at {_at(self.xy)}. Check that the cup "
                       "reaches it and holds on (scripts/jog.py: go above it, `feel` down, `g`, `z+30`).")

    def _landed(self, at: np.ndarray) -> np.ndarray | None:
        self.stats["placed"] += 1
        if self.stats["placed"] % 10 == 0:
            self.say(f"  {self.stats['placed']} placements done")
        self.unseen = 0
        # Only worth anything if I knew where it was when I picked it up.
        known, self.picked_at = self.sure, self.xy
        self.xy, self.sure = at, True
        return at.copy() if known else None

    def _elsewhere(self, spots: list[np.ndarray], goal: np.ndarray) -> None:
        """Not where I put it and not where it was: dropped on the way, or I can't see it."""
        on_table = self._near(spots, goal, 1e9)
        if on_table is not None:
            self.stats["slipped"] += 1
            self.say(f"  the checker slipped: it's at {_at(on_table)}, not {_at(goal)}")
            self.xy, self.sure, self.unseen = on_table, True, 0
            if self.stats["slipped"] >= 5:
                raise PuckLost("The checker keeps slipping off on the way. Try a clean one, a higher vacuum.grip_wait, "
                               "and look for a leak in the tube.")
            return None
        # Glare or a shadow, maybe. It should still be within a few mm of where I put
        # it, which is close enough for the cup to find it again.
        self.stats["unseen"] += 1
        self.unseen += 1
        self.xy, self.sure = goal.copy(), False
        if self.unseen >= 3:
            raise PuckLost(f"I haven't seen the checker for three goes; the last place I put it was {_at(goal)}.")
        return None


def _at(xy) -> str:
    return f"({xy[0]:.0f}, {xy[1]:.0f})"
