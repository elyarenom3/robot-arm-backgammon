"""A simulated table: checkers, dice and the cube as physical objects.

It is deliberately simple physics, just enough to make the robot's software face the
problems the real table will give it:
  * suction only works if the cup is centred well enough on a flat top and its whole
    lip is touching: the bellows give a few millimetres of squash, and a tilted cup
    needs some of that just to lay its lip flat. Nothing tells the robot whether it
    worked: there's no pressure sensor, unless I ask for one;
  * once it has sealed, the folds pull the checker up by as much as they can squash;
  * a released checker slips a little, lands on whatever is under it, and tilts if it
    ends up half on top of another one;
  * dice dropped in the tower come out somewhere random in the tray, now and then
    cocked against the wall;
  * the human puts checkers down sloppily and sometimes leaves one between points.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..arm.sim import SimArm
from ..arm.vacuum import SimVacuum
from ..core.position import Color
from ..rig.frames import MountTransform
from ..rig.geometry import BoardGeometry, Place, Slot


@dataclass(eq=False)  # physical objects: two checkers are never 'equal'
class Checker:
    color: Color
    pos: np.ndarray  # x, y, z of the bottom face centre
    tilted: bool = False
    uid: int = 0
    thickness: float = 11.0

    @property
    def top(self) -> float:
        return float(self.pos[2]) + self.thickness


@dataclass(eq=False)  # physical objects: two checkers are never 'equal'
class Die:
    value: int
    pos: np.ndarray  # x, y, z of the bottom face centre
    yaw: float = 0.0
    cocked: bool = False
    uid: int = 0
    tilt: float = 0.0  # radians, when cocked against a wall or another die

    def top(self, size: float) -> tuple[np.ndarray, float]:
        """Centre (xy) and height of the face that points up. A cocked die's top face
        is tipped and shifted sideways from where its base sits, so that is where the
        camera sees it and where the cup has to go."""
        tilt = self.tilt if self.cocked else 0.0
        st, ct = math.sin(tilt), math.cos(tilt)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        xy = self.pos[:2] + np.array([sy * st * size, -cy * st * size])
        return xy, float(self.pos[2] + ct * size + st * size / 2)


@dataclass(eq=False)  # physical objects: two checkers are never 'equal'
class CubeObj:
    value: int = 1  # face showing (2..64, 1 shown as 64 face)
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0


class WorldVacuum(SimVacuum):
    def __init__(self, world: SimWorld, sensor: bool = False, grip_wait: float = 0.3, release_wait: float = 0.25):
        super().__init__(sensor)
        self.world = world
        if not sensor:
            self.grip_wait, self.release_wait = grip_wait, release_wait

    def grip(self) -> None:
        super().grip()
        self.sealed = self.world._try_grip()

    def release(self) -> None:
        self.world._release(by="cup")
        super().release()

    def holding(self) -> bool | None:
        if not self.has_sensor:
            return None
        # The pump keeps pulling while the arm moves, so contact made after switching
        # it on still seals (that is how probing works).
        if self.on and not self.sealed:
            self.sealed = self.world._try_grip()
        return self.on and self.sealed

    def wait_for_seal(self, timeout: float = 0.6, poll: float = 0.03) -> bool | None:
        return self.holding()


class SimWorld:
    def __init__(self, geom: BoardGeometry, arm: SimArm, mount: MountTransform | None = None, seed: int = 0,
                 slip: float = 0.3, p_cocked: float = 0.02, human_sloppiness: float = 2.5,
                 p_grip_cocked: float = 0.7, sensor: bool = False, p_miss: float = 0.0):
        self.geom = geom
        self.arm = arm
        cfg = geom.cfg
        self.mount = mount or MountTransform.from_config(cfg)
        self.rng = np.random.default_rng(seed)
        self.slip = slip
        self.p_cocked = p_cocked
        # A bellows cup copes with a tilted top face only some of the time.
        self.p_grip_cocked = p_grip_cocked
        self.slide_off = 0.75  # in diameters, see _release
        self.human_sloppiness = human_sloppiness
        self.cd = geom.cd
        self.ct = geom.ct
        self.cup_r = float(cfg.get("tool.cup_diameter", 10.0)) / 2
        self.compliance = float(cfg.get("tool.compliance", 4.0))
        self.lip_flex = 1.0  # what a soft lip makes up for at its edge, mm
        self.cup_lean = math.radians(float(cfg.get("tool.cup_lean_deg", 0.0)))
        self.p_miss = p_miss  # grips that don't take for no good reason (dust, a scratch)
        # How far each grip pushed past what the bellows can give, when it did (mm).
        self.squashed: list[float] = []
        self.die_size = float(cfg.get("fixtures.die_size", 19.0))
        self.cube_size = float(cfg.get("fixtures.cube_size", 25.0))
        self.checkers: list[Checker] = []
        self.dice: list[Die] = []
        self.cube = CubeObj(1, np.array([*geom.cube_pose("centre").xy(), 0.0]))
        self.held = None
        self.held_by = ""  # "cup" or "jaw"
        self._held_offset, self._held_yaw = np.zeros(2), 0.0
        vac = cfg.get("vacuum") or {}
        self.vacuum = WorldVacuum(self, sensor, float(vac.get("grip_wait", 0.3)), float(vac.get("release_wait", 0.25)))
        # The stock gripper's jaw, for the learned dice skill: it grips a die between
        # the moving jaw and the cup sleeve on the fixed jaw. In here it grips at the
        # tool point, which is close enough to test the plumbing, not the physics.
        self.jaw_open = False
        self.jaw_closes_at = 2.5  # commanded angle from which I count the jaw as closing
        self.jaw_on_die = 2.75  # where a 19 mm die stops it (3.14 is fully shut)
        self.p_jaw_cocked = 0.5  # a die leaning on the wall is awkward to get the jaws round
        arm.on_gripper = self._jaw
        self.events: list[str] = []
        self.hands: list[np.ndarray] = []  # polygons of hands over the table, for the camera
        self._uid = 0

    # ------------------------------------------------------------------ setup
    def _next_uid(self) -> int:
        self._uid += 1
        return self._uid

    def set_position(self, white: Sequence[int], black: Sequence[int], sloppiness: float = 0.0) -> None:
        """Lay out checkers for a position (each side's own 25-entry array)."""
        from ..manip.planner import _Heights, side_locations

        self.checkers = []
        heights = _Heights([0] * 25, [0] * 25)
        heights.h.clear()  # start from an empty table
        for color, side in ((Color.WHITE, white), (Color.BLACK, black)):
            for loc, n in side_locations(side, color).items():
                for _ in range(n):
                    slot = heights.put(loc, color)
                    self._drop_new(color, slot, sloppiness)

    def _nudge(self, xy: np.ndarray, exclude=None, lo: float = 0.45) -> np.ndarray:
        """What a hand does: a checker put down overlapping a neighbour's edge gets
        pushed flush against it rather than left leaning on it. With a higher `lo` it is
        what gravity does to a dropped checker that only clips a neighbour's rounded rim:
        it slides off."""
        xy = np.asarray(xy, float).copy()
        for _ in range(4):
            moved = False
            for c in self.checkers:
                if c is exclude or c is self.held:
                    continue
                v = xy - c.pos[:2]
                d = float(np.linalg.norm(v))
                if lo * self.cd < d < 0.98 * self.cd:
                    xy = c.pos[:2] + v / d * 0.98 * self.cd
                    moved = True
            if not moved:
                break
        return xy

    def _cube_overlap(self, xy: np.ndarray) -> np.ndarray:
        """How far a checker at xy would have to move (and which way) to clear the cube;
        zero if it isn't in its way."""
        half = self.cube_size / 2
        v = np.asarray(xy, float) - self.cube.pos[:2]
        near = np.clip(v, -half, half)
        d = float(np.linalg.norm(v - near))
        if d >= self.cd / 2 or self.cube is self.held:
            return np.zeros(2)
        out = (v - near) / d if d > 1e-6 else np.array([0.0, math.copysign(1.0, v[1])])
        return out * (self.cd / 2 - d)

    def _drop_new(self, color: Color, slot: Slot, sloppiness: float) -> Checker:
        pose = self.geom.pose(slot)
        xy = pose.xy() + (self.rng.normal(0, sloppiness, 2) if sloppiness else 0.0)
        if sloppiness:
            xy = self._nudge(xy)
        c = Checker(color, np.array([xy[0], xy[1], 0.0]), uid=self._next_uid(), thickness=self.ct)
        c.pos[2], c.tilted = self._support(xy, exclude=c)
        self.checkers.append(c)
        return c

    def set_dice(self, values: Sequence[int]) -> None:
        self.dice = []
        for v in values:
            self.dice.append(Die(int(v), np.array([*self._tray_spot(), 0.0]), self.rng.uniform(0, math.pi / 2), False, self._next_uid()))

    # ------------------------------------------------------------------ physics helpers
    def tip(self) -> np.ndarray:
        """Where the cup really is, in the board frame."""
        return self.mount.arm_to_board(self.arm.true_tip())

    def _support(self, xy: np.ndarray, exclude=None) -> tuple[float, bool]:
        """Resting height for a checker dropped at xy, and whether it ends up tilted.

        Closer than 0.9 diameters to another checker and it lands on top of it (tilted
        unless it is nearly centred); further apart and it just nudges up against it."""
        z, tilted = 0.0, False
        for c in self.checkers:
            if c is exclude or c is self.held:
                continue
            d = float(np.linalg.norm(c.pos[:2] - xy))
            if d < self.cd * 0.9 and c.top > z:
                z = c.top
                tilted = d > 0.3 * self.cd
        if z < self.cube_size and np.linalg.norm(self._cube_overlap(xy)) > 0.5:
            return z, True  # leaning on the cube
        return z, tilted

    def _tray_spot(self) -> np.ndarray:
        x0, y0, x1, y1 = self.geom.dice_tray()
        m = self.die_size * 0.75
        for _ in range(100):
            p = self.rng.uniform([x0 + m, y0 + m], [x1 - m, y1 - m])
            if all(np.linalg.norm(p - d.pos[:2]) > self.die_size * 1.5 for d in self.dice if d is not self.held):
                return p
        return p

    def _cup_yaw(self) -> float:
        """Which way round the cup is: it turns with the arm's base."""
        return self.arm.true_joints()["base"]

    @property
    def held_offset(self) -> np.ndarray:
        """Where the middle of what I'm holding is, from the cup. Pick something up off
        centre and it swings round the cup as the base turns."""
        d = self._cup_yaw() - self._held_yaw
        c, s = math.cos(d), math.sin(d)
        return np.array([[c, -s], [s, c]]) @ self._held_offset

    @held_offset.setter
    def held_offset(self, xy) -> None:
        self._held_offset, self._held_yaw = np.asarray(xy, float), self._cup_yaw()

    def cup_tilt(self) -> float:
        """How far off square the cup is to a level surface (radians)."""
        return abs(self.arm.true_pitch() + self.cup_lean - math.pi / 2)

    def _seals_on(self, top: float, tip_z: float) -> bool:
        """Is the lip down all the way round on a level surface at `top`?

        tip_z is where the middle of the lip would be if nothing were in its way. A cup
        tilted by t has one side of its lip r sin(t) higher than that, so it has to be
        pushed in at least that far (less what the soft lip gives)."""
        press = top - tip_z
        edge = self.cup_r * math.sin(self.cup_tilt())
        return press >= max(-0.3, edge - self.lip_flex)

    def _note_squash(self, top: float, tip_z: float) -> None:
        """The low side of the lip runs out of folds first; past that the arm is
        pushing on whatever is underneath."""
        over = (top - tip_z) + self.cup_r * math.sin(self.cup_tilt()) - self.compliance - self.lip_flex
        if over > 0:
            self.squashed.append(round(over, 2))

    def _try_grip(self) -> bool:
        tip = self.tip()
        if self.held is not None:
            return True
        # Pushing a little too far still seals (and goes down in `squashed`). Further than
        # a whole checker and I can't have come down on top of it.
        deepest = self.compliance + self.ct
        candidates = []
        for c in self.checkers:
            d = float(np.linalg.norm(c.pos[:2] - tip[:2]))
            if d <= self.cd / 2 - self.cup_r and c.top - tip[2] <= deepest and self._seals_on(c.top, tip[2]) and not c.tilted:
                candidates.append((c.top, c))
        for die in self.dice:
            top_xy, top = die.top(self.die_size)
            d = float(np.linalg.norm(top_xy - tip[:2]))
            if d <= self.die_size / 2 - self.cup_r + 0.5 and top - tip[2] <= deepest and self._seals_on(top, tip[2]) and (
                    not die.cocked or self.rng.random() < self.p_grip_cocked):
                candidates.append((top, die))
        d = float(np.linalg.norm(self.cube.pos[:2] - tip[:2]))
        top = self.cube.pos[2] + self.cube_size
        if d <= self.cube_size / 2 - self.cup_r + 0.5 and top - tip[2] <= deepest and self._seals_on(top, tip[2]):
            candidates.append((top, self.cube))
        if not candidates:
            # Pressed onto bare board: the cup seals on the surface (that is how I probe
            # heights during calibration), but there is nothing to carry.
            x0, y0, x1, y1 = self.geom.field_bounds()
            if self._seals_on(0.0, tip[2]) and x0 <= tip[0] <= x1 and y0 <= tip[1] <= y1:
                self.events.append("seal on board")
                return True
            self.events.append("miss")
            return False
        top, obj = max(candidates, key=lambda t: t[0])
        self._note_squash(top, float(tip[2]))
        # It must be the top of its stack: nothing resting on it.
        if isinstance(obj, Checker) and any(o is not obj and o.pos[2] > obj.pos[2] + 1 and
                                            np.linalg.norm(o.pos[:2] - obj.pos[:2]) < self.cd * 0.9 for o in self.checkers):
            self.events.append("covered")
            return False
        if self.p_miss and self.rng.random() < self.p_miss:
            self.events.append("leak")
            return False
        self.held = obj
        self.held_by = "cup"
        self.held_offset = obj.pos[:2] - tip[:2]
        self.events.append(f"grip {type(obj).__name__.lower()}")
        return True

    def _jaw(self, cmd: float) -> float:
        """The jaw was told to go to `cmd`: where does it really end up?"""
        closing = cmd >= self.jaw_closes_at
        if self.held is not None and self.held_by == "cup":
            self.jaw_open = not closing
            return cmd
        if not closing:
            if self.held is not None and self.held_by == "jaw":
                self._release(by="jaw")
            self.jaw_open = True
            return cmd
        if self.held is not None:  # already holding a die in the jaw
            return min(cmd, self.jaw_on_die)
        was_open, self.jaw_open = self.jaw_open, False
        if not was_open:
            return cmd  # pushing a shut jaw onto something doesn't pick it up
        tip = self.tip()
        for die in self.dice:
            d = float(np.linalg.norm(die.pos[:2] - tip[:2]))
            if d <= 5.0 and 0.2 * self.die_size <= tip[2] <= 0.9 * self.die_size and (
                    not die.cocked or self.rng.random() < self.p_jaw_cocked):
                self.held, self.held_by = die, "jaw"
                self.held_offset = die.pos[:2] - tip[:2]
                self.events.append("jaw grip die")
                return min(cmd, self.jaw_on_die)
        self.events.append("jaw miss")
        return cmd

    def held_top(self, tip: np.ndarray) -> float:
        """Height of the top of whatever is on the cup: the vacuum closes the folds, so
        it hangs that much above where the empty lip would be. (The jaw doesn't.)"""
        return float(tip[2]) + (self.compliance if self.held_by == "cup" else 0.0)

    def _release(self, by: str | None = None) -> None:
        if self.held is None or (by is not None and self.held_by != by):
            return
        obj, self.held = self.held, None
        tip = self.tip()
        xy = tip[:2] + self.held_offset + self.rng.normal(0, self.slip, 2)
        if isinstance(obj, Die):
            mouth = self.geom.tower_mouth()
            if np.linalg.norm(tip[:2] - mouth.xy()) < 20 and tip[2] > mouth.z - 25:
                obj.value = int(self.rng.integers(1, 7))
                obj.pos = np.array([*self._tray_spot(), 0.0])
                obj.yaw = float(self.rng.uniform(0, math.pi / 2))
                obj.cocked = bool(self.rng.random() < self.p_cocked)
                obj.tilt = math.radians(self.rng.uniform(18, 28)) if obj.cocked else 0.0
                self.events.append(f"tumble {obj.value}{' cocked' if obj.cocked else ''}")
                return
            obj.pos = np.array([xy[0], xy[1], 0.0])
            obj.cocked, obj.tilt = False, 0.0
            return
        if isinstance(obj, CubeObj):
            obj.pos = np.array([xy[0], xy[1], 0.0])
            return
        # Its rim is rounded: overlapping a neighbour by less than a quarter of a diameter
        # it slides off and ends up flush; more than that and it lands on top, tilted.
        xy = self._nudge(xy, exclude=obj, lo=self.slide_off)
        z, tilted = self._support(xy, exclude=obj)
        drop = self.held_top(tip) - self.ct - z
        if drop < -1.0:
            self.squashed.append(round(-drop, 2))
        if drop > 8.0:
            # Dropped from high up: it bounces somewhere nearby.
            xy = xy + self.rng.normal(0, 4.0, 2)
            z, tilted = self._support(xy, exclude=obj)
        obj.pos = np.array([xy[0], xy[1], z])
        obj.tilted = tilted
        self.events.append("release" + (" tilted" if tilted else ""))

    # ------------------------------------------------------------------ the human
    def human_transfer(self, color: Color, src: Slot, dst: Slot) -> None:
        """The human moves one checker by hand: picked from wherever it really is,
        put down roughly where it belongs."""
        c = self.find_checker(src, color)
        if c is None:
            raise ValueError(f"no {color.name} checker at {src}")
        pose = self.geom.pose(dst)
        self.checkers = [o for o in self.checkers if o is not c]
        xy = self._nudge(pose.xy() + self.rng.normal(0, self.human_sloppiness, 2))
        if dst.place is Place.BAR:
            xy = self._anywhere_on_the_bar(xy)
        c.pos = np.array([xy[0], xy[1], 0.0])
        c.pos[2], c.tilted = self._support(xy, exclude=c)
        c.tilted = False  # people square their stacks up
        self.checkers.append(c)

    def _anywhere_on_the_bar(self, otherwise: np.ndarray) -> np.ndarray:
        """Nobody thinks about where on the bar they put a checker, only that it's clear
        of whatever is there already."""
        r = self.cd / 2
        for _ in range(50):
            xy = np.array([self.geom.bar_x + self.rng.normal(0, 1.5), self.rng.uniform(r, self.geom.depth - r)])
            if not self._cube_overlap(xy).any() and all(np.linalg.norm(c.pos[:2] - xy) > self.cd + 2 for c in self.checkers):
                return xy
        return otherwise

    def human_roll(self) -> list[int]:
        for d in self.dice:
            d.value = int(self.rng.integers(1, 7))
            d.pos = np.array([*self._tray_spot(), 0.0])
            d.yaw = float(self.rng.uniform(0, math.pi / 2))
            d.cocked = bool(self.rng.random() < self.p_cocked)
            d.tilt = math.radians(self.rng.uniform(18, 28)) if d.cocked else 0.0
        return [d.value for d in self.dice]

    # ------------------------------------------------------------------ queries
    def find_checker(self, slot: Slot, color: Color | None = None, near=None) -> Checker | None:
        """The physical checker that best matches a slot: right colour, nearest the slot
        centre (or `near`), and on top of its stack."""
        pose = self.geom.pose(slot)
        at = pose.xy() if near is None else np.asarray(near, float)
        some = [c for c in self.checkers if color is None or c.color is color]
        if slot.place is Place.BAR:
            some = [c for c in some if self.geom.locate(c.pos[0], c.pos[1])[0] == "bar"]
        best = min(some, key=lambda c: float(np.linalg.norm(c.pos[:2] - at)) + 0.5 * abs(c.top - pose.z), default=None)
        if best is None or slot.place is Place.BAR:  # people leave those anywhere on the bar
            return best
        return best if float(np.linalg.norm(best.pos[:2] - at)) + 0.5 * abs(best.top - pose.z) < self.cd else None

    def top_checker_near(self, xy, color: Color | None = None, radius: float | None = None) -> Checker | None:
        r = radius if radius is not None else self.cd * 0.8
        near = [c for c in self.checkers if (color is None or c.color is color) and np.linalg.norm(c.pos[:2] - xy) < r]
        return max(near, key=lambda c: c.pos[2]) if near else None

    def counts(self) -> tuple[list[int], list[int], dict]:
        """Read the table back into (white, black) 25-entry arrays by region, plus
        problems: checkers outside any region, tilted ones."""
        from ..core.position import to_absolute_point

        sides = {Color.WHITE: [0] * 25, Color.BLACK: [0] * 25}
        problems = {"outside": [], "tilted": []}
        for c in self.checkers:
            where, idx = self.geom.locate(c.pos[0], c.pos[1])
            if c.tilted:
                problems["tilted"].append(c.uid)
            if where == "point":
                own = to_absolute_point(c.color, idx)  # absolute <-> own is the same map both ways
                sides[c.color][own - 1] += 1
            elif where == "bar":
                sides[c.color][24] += 1
            elif where == "off" or self._in_human_off(c.pos):
                pass
            else:
                problems["outside"].append(c.uid)
        return sides[Color.WHITE], sides[Color.BLACK], problems

    def _in_human_off(self, pos) -> bool:
        x0, y0, x1, y1 = self.geom.fixtures["human_bearoff_region"]
        return x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1

    def slot_error(self, slot: Slot, color: Color) -> float:
        c = self.find_checker(slot, color)
        return math.inf if c is None else float(np.linalg.norm(c.pos[:2] - self.geom.pose(slot).xy()))

    def snapshot(self) -> dict:
        tip = self.tip()
        held_xy = tip[:2] + self.held_offset if self.held is not None else None
        out = {"checkers": [], "dice": [], "cube": None, "tip": tip, "hands": [h.copy() for h in self.hands]}
        for c in self.checkers:
            pos = c.pos.copy()
            if c is self.held:
                pos = np.array([held_xy[0], held_xy[1], self.held_top(tip) - self.ct])
            out["checkers"].append({"color": c.color, "pos": pos, "tilted": c.tilted, "uid": c.uid})
        for d in self.dice:
            pos = d.pos.copy()
            if d is self.held:
                below = self.die_size / 2 if self.held_by == "jaw" else self.die_size
                pos = np.array([held_xy[0], held_xy[1], self.held_top(tip) - below])
            out["dice"].append({"value": d.value, "pos": pos, "yaw": d.yaw, "cocked": d.cocked, "uid": d.uid,
                                "tilt": d.tilt})
        out["cube"] = {"value": self.cube.value, "pos": self.cube.pos.copy(), "yaw": self.cube.yaw}
        return out


def slot_for(place: Place, index: int, k: int, color: Color) -> Slot:
    return Slot(place, index, k, color)
