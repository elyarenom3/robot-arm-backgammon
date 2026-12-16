"""Pick, place, roll and cube primitives on top of the arm controller and the vacuum."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..arm.controller import ArmController
from ..arm.vacuum import Vacuum
from ..rig.geometry import BoardGeometry, Pose


class ManipulationError(RuntimeError):
    """Something I could not fix by retrying; the game manager asks the human for help."""


@dataclass
class Heights:
    pick_press: float = 2.0  # aim this far below the top, so the bellows squash half way
    # Let go this far above where the checker will rest (below it, when negative: the
    # bellows pull a held checker up by about their travel).
    place_clearance: float = -2.0
    drop_above_mouth: float = 12.0
    tower_clearance: float = 15.0  # how far above the rim anything crosses the tower
    cup_radius: float = 5.0
    travel: float = 4.0  # how far the bellows squash

    @staticmethod
    def from_config(cfg) -> Heights:
        h, t = cfg["heights"], cfg["tool"]
        return Heights(float(h.get("pick_press", 2.0)), float(h.get("place_clearance", -2.0)),
                       cup_radius=float(t.get("cup_diameter", 10.0)) / 2, travel=float(t.get("compliance", 4.0)))

    def press(self, tilt: float) -> float:
        """How far below an object's top to aim, with the cup `tilt` radians off square.

        Half the travel leaves the same room for the top being higher or lower than I
        think. A tilted cup's lip starts with one side up in the air, and has to be
        pushed in that much further before it lies flat and can seal."""
        return min(max(self.pick_press, self.cup_radius * math.sin(abs(tilt))), max(self.travel, self.pick_press))


class Manipulator:
    def __init__(self, ctl: ArmController, vacuum: Vacuum, geom: BoardGeometry, heights: Heights | None = None,
                 seal_check: Callable[[], bool | None] | None = None):
        self.ctl = ctl
        self.vacuum = vacuum
        self.geom = geom
        self.h = heights or Heights.from_config(geom.cfg)
        self.seal_check = seal_check
        self.holding = False
        self.stats = {"picks": 0, "pick_fails": 0, "places": 0}

    def _grip(self) -> bool | None:
        """Suction on, and wait until it has hold. None: there's no way to tell here."""
        self.vacuum.grip()
        if not self.vacuum.has_sensor:
            self.ctl.driver.wait(self.vacuum.grip_wait)
        s = self.vacuum.wait_for_seal()
        if s is None and self.seal_check is not None:
            s = self.seal_check()
        return s

    def _let_go(self, extra: float = 0.1) -> None:
        self.vacuum.release()
        self.ctl.driver.wait(self.vacuum.release_wait + extra)
        self.holding = False

    def pick(self, xy, top_z: float) -> bool | None:
        """Pick whatever has its top face at (xy, top_z). True/False if I can tell from
        the vacuum sensor, None if I can't (the camera will tell later)."""
        self.stats["picks"] += 1
        top = np.array([xy[0], xy[1], top_z], float)
        tilt = self.ctl.cup_tilt(self.ctl.approach_pitch(top))
        self.ctl.move_to(top - [0.0, 0.0, self.h.press(tilt)])
        ok = self._grip()
        if ok is False:
            self.vacuum.release()
            self.stats["pick_fails"] += 1
            self.ctl.lift()
            return False
        self.ctl.lift()
        self.holding = True
        return ok

    def place(self, xy, rest_top_z: float) -> None:
        """Put the held object down so that its top face ends at rest_top_z."""
        self.stats["places"] += 1
        self.ctl.move_to(np.array([xy[0], xy[1], rest_top_z + self.h.place_clearance]))
        self._let_go()
        self.ctl.lift()

    def pick_pose(self, pose: Pose) -> bool | None:
        return self.pick(pose.xy(), pose.z)

    def place_pose(self, pose: Pose) -> None:
        self.place(pose.xy(), pose.z)

    # ------------------------------------------------------------------ dice and cube
    def tower_clear_z(self, hanging: float = 0.0) -> float:
        """Tool height that keeps `hanging` mm of whatever I carry clear above the
        tower's rim, the tallest thing on the table."""
        return self.geom.tower_mouth().z + hanging + self.h.tower_clearance

    def drop_in_tower(self) -> None:
        """Straight up, across, down into the funnel, let go, then away.

        The die hangs a die's height below the cup and the drop point is only just above
        the rim, so the diagonal moves I use everywhere else would carry it through the
        tower's wall on the way in, and take the cup through it on the way out."""
        m = self.geom.tower_mouth()
        ctl = self.ctl
        clear = self.tower_clear_z(float(self.geom.fixtures["die_size"]))
        if ctl.current is None:
            ctl.sync()
        if ctl.current[2] < clear - 0.5:
            ctl.lift(dz=clear - ctl.current[2])
        above = np.array([m.x, m.y, clear])
        ctl.transit(above, ctl._transit_pitch(above, ctl.pitch_for(above)))
        ctl.line(np.array([m.x, m.y, m.z + self.h.drop_above_mouth]), speed=ctl.limits.v_descend * 3, adapt=True)
        self._let_go(0.2)
        self.leave_tower()

    def leave_tower(self) -> None:
        """Up above the rim, then across to over the middle of the tray before anything
        heads down again (the tower stands against the tray's far wall)."""
        ctl = self.ctl
        clear = self.tower_clear_z()
        if ctl.current[2] < clear - 0.5:
            ctl.lift(dz=clear - ctl.current[2])
        x0, y0, x1, y1 = self.geom.dice_tray()
        ctl.line(np.array([(x0 + x1) / 2, (y0 + y1) / 2, ctl.current[2]]), adapt=True)

    def roll_dice(self, dice_xy: list) -> int:
        """Pick each die from where the camera saw it and drop it down the tower.
        Returns how many dice went in, as far as I can tell: without a pressure sensor
        that's all of them, and the caller has to look whether any stayed behind."""
        size = float(self.geom.fixtures["die_size"])
        n = 0
        for xy in dice_xy:
            for _ in range(2):
                if self.pick(xy, size) is not False:
                    self.drop_in_tower()
                    n += 1
                    break
        return n

    def move_cube(self, src: str, dst: str, src_xy=None) -> bool:
        """False if I know I didn't get hold of it (without a sensor, I don't)."""
        size = float(self.geom.fixtures["cube_size"])
        a = self.geom.cube_pose(src).xy() if src_xy is None else np.asarray(src_xy, float)
        if self.pick(a, size) is False:
            return False
        self.place(self.geom.cube_pose(dst).xy(), size)
        return True

    def park(self) -> None:
        self.ctl.park()
