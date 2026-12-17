"""Which of the checkers I see is the one that belongs in a slot?"""

from __future__ import annotations

import numpy as np

from ..core.position import Color
from ..rig.geometry import BoardGeometry, Place, Slot
from .detect import Detection


def find_in_slot(geom: BoardGeometry, seen: list[Detection], color: Color, slot: Slot,
                 near=None) -> tuple[Detection, float] | None:
    """The checker of this colour that's in `slot` and how high its top is, or None.
    `near`: where I put it myself, if that isn't quite where the slot is. Then it's there
    or it's nowhere."""
    mine = [d for d in seen if d.color is color]
    if slot.place is Place.BAR and near is None:
        return _on_the_bar(geom, mine, slot)
    pose = geom.pose(slot)
    best = _nearest(geom, mine, pose.xy() if near is None else near)
    return None if best is None else (best, pose.z)


def _nearest(geom: BoardGeometry, dets: list[Detection], xy) -> Detection | None:
    dist = [float(np.hypot(d.x - xy[0], d.y - xy[1])) for d in dets]
    i = int(np.argmin(dist)) if dist else -1
    return dets[i] if dist and dist[i] < geom.cd * 0.8 else None


def _on_the_bar(geom: BoardGeometry, dets: list[Detection], slot: Slot) -> tuple[Detection, float] | None:
    """People don't know about my bar slots: they leave a checker they hit anywhere on the
    bar. So however many there are, that's how many slots are in use. Those keep the checker
    that's near them, and the rest of the checkers fill the empty ones in order, nearest the
    middle first. (One near a slot that isn't in use is one of the rest: with a single
    checker on the bar, it's the one I'm after wherever it is.)

    More of them than I have slots for doesn't mean they're stacked, as mine would be: if I
    can see them all, they're all flat. It's when I'm after one more than I can see that some
    are on top of others."""
    on_bar = [d for d in dets if geom.locate(d.x, d.y)[0] == "bar"]
    if not on_bar:
        return None
    loose = sorted(on_bar, key=lambda d: abs(d.y - geom.depth / 2))
    order: list = []
    for k in range(min(len(on_bar), int(geom.fixtures["bar_slots"]))):
        d = _nearest(geom, loose, geom.pose(Slot(Place.BAR, slot.index, k, slot.color)).xy())
        loose = [o for o in loose if o is not d]  # one halfway between two slots only counts once
        order.append(d)
    order = [loose.pop(0) if d is None else d for d in order]
    layer, k = divmod(slot.k, len(on_bar))
    return (order + loose)[k], (layer + 1) * geom.ct
