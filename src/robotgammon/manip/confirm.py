"""Did the checker come along? Asking the camera, since the cup can't tell me.

Without a pressure sensor a pick that failed feels exactly like one that worked, and
carrying on regardless gets worse quickly: if the first half of a hit never leaves its
point, I put my own checker down on top of it. So after every transfer the executor
asks me, and I look at the spot the checker should have left.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..rig.geometry import BoardGeometry
from .planner import Transfer


def seen_at(view, xy, color, radius: float) -> bool:
    """Is there a checker of this colour within `radius` of xy in a board view?"""
    return any(d.color is color and np.hypot(d.x - xy[0], d.y - xy[1]) <= radius
               for d in getattr(view, "detections", []))


class PickConfirmer:
    """confirm(transfer, picked, placed_xy, was_seen) for the Executor.

    look()         a fresh board view (anything with .detections)
    park()         get the arm out of the picture
    hidden(xy, z)  is the arm in front of this spot right now?
    """

    def __init__(self, geom: BoardGeometry, look: Callable[[], object], park: Callable[[], None],
                 hidden: Callable[[np.ndarray, float], bool]):
        self.geom = geom
        self.look = look
        self.park = park
        self.hidden = hidden
        # A checker still there is within a few mm of where it was; a neighbour is a
        # whole diameter away.
        self.radius = 0.4 * geom.cd
        self.stats = {"asked": 0, "parked": 0, "missed": 0}

    def _alone(self, z: float) -> bool:
        """Is this the top of a single checker? On a stack there's another one right
        underneath in the same place, so seeing one there means nothing."""
        return z < self.geom.ct + 0.5

    def __call__(self, t: Transfer, picked, placed_xy, was_seen: bool = True) -> bool | None:
        """picked: where the top of the checker was, x, y and z.

        Where I never saw a checker, not seeing one afterwards doesn't mean I have it. Then
        (was_seen False) only seeing it arrive will do."""
        self.stats["asked"] += 1
        picked_xy, src_z, dst_z = np.asarray(picked, float)[:2], float(picked[2]), self.geom.pose(t.dst).z
        if was_seen and self._alone(src_z) and not self.hidden(picked_xy, src_z) and \
                not seen_at(self.look(), picked_xy, t.color, self.radius):
            return True
        # The arm is in the way, or it's a stack, or the checker does seem to be there
        # still. Any of those deserves a proper look at both ends.
        self.stats["parked"] += 1
        self.park()
        view = self.look()
        if self._alone(dst_z) and seen_at(view, placed_xy, t.color, self.radius):
            return True
        if self._alone(src_z) and was_seen:
            came = not seen_at(view, picked_xy, t.color, self.radius)
        elif self._alone(dst_z):
            came = False
        else:
            return None  # from one stack to another: the final look at the board decides
        if not came:
            self.stats["missed"] += 1
        return came
