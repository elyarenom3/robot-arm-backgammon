import numpy as np
import pytest

from robotgammon.core.notation import parse_play
from robotgammon.core.position import INITIAL_SIDE, Color, Position
from robotgammon.manip.executor import Executor
from robotgammon.manip.planner import plan_play, travel_mm
from robotgammon.rig.config import RigConfig
from robotgammon.rig.geometry import BoardGeometry, Place, Slot
from robotgammon.sim.rig import build_sim_rig, oracle_observer


@pytest.fixture(scope="module")
def geom():
    return BoardGeometry(RigConfig.load())


def side(points: dict[int, int], bar: int = 0) -> tuple[int, ...]:
    s = [0] * 25
    for p, n in points.items():
        s[p - 1] = n
    s[24] = bar
    return tuple(s)


def test_opening_31_is_two_transfers(geom):
    white, black = INITIAL_SIDE, INITIAL_SIDE
    play = parse_play(Position(white, black), 3, 1, "8/5 6/5")
    ts = plan_play(white, black, Color.WHITE, play, geom)
    assert len(ts) == 2 and {t.kind for t in ts} == {"move"}
    srcs = {(t.src.index, t.src.k) for t in ts}
    assert srcs == {(8, 2), (6, 4)}
    assert sorted(t.dst.k for t in ts) == [0, 1] and all(t.dst.index == 5 for t in ts)


def test_hit_and_continue_moves_once(geom):
    # White 24/18*/13 with 6-5: black blot on white's 18 = black's 7.
    white = side({24: 2, 13: 5, 8: 3, 6: 5})
    black = side({7: 1, 24: 2, 13: 5, 8: 2, 6: 5})
    play = parse_play(Position(white, black), 6, 5, "24/18*/13")
    ts = plan_play(white, black, Color.WHITE, play, geom)
    assert [t.kind for t in ts] == ["hit", "move"]
    hit, move = ts
    assert hit.color is Color.BLACK and hit.src.index == 18 and hit.dst.place is Place.BAR
    assert move.src.index == 24 and move.dst.index == 13 and move.dst.k == 5


def test_entering_with_a_hit_and_bearing_off(geom):
    white = side({6: 4, 5: 2, 3: 3, 1: 3}, bar=1)  # 13 on board + 1 on bar, 1 off
    black = side({22: 1, 13: 6, 8: 3, 6: 5})  # black blot on white's 3? no: black 22 = white 3 -> occupied by white
    black = side({21: 1, 13: 6, 8: 3, 6: 5})  # black's 21 = white's 4
    play = parse_play(Position(white, black), 4, 2, "bar/21 6/4*")
    ts = plan_play(white, black, Color.WHITE, play, geom)
    assert ts[0].kind == "hit" and ts[0].src.index == 4
    kinds = sorted(t.kind for t in ts[1:])
    assert kinds == ["enter", "move"]

    white = side({6: 2, 5: 3, 4: 1, 1: 2})  # 8 checkers left, 7 already off
    black = side({24: 3, 20: 2, 13: 5, 8: 5})
    play = parse_play(Position(white, black), 6, 5, "6/off 5/off")
    ts = plan_play(white, black, Color.WHITE, play, geom)
    assert [t.kind for t in ts] == ["bearoff", "bearoff"]
    assert sorted(t.dst.k for t in ts) == [7, 8]


def test_assignment_minimises_travel(geom):
    import itertools

    from robotgammon.manip.planner import Transfer, _Heights, _realize

    white = side({24: 2, 13: 5, 8: 3, 6: 5})
    black = INITIAL_SIDE
    play = parse_play(Position(white, black), 6, 6, "24/18(2) 13/7(2)")
    ts = plan_play(white, black, Color.WHITE, play, geom)
    assert len(ts) == 4
    start = [242.0, -40.0]
    best = travel_mm(ts, geom, start)
    srcs = [("point", 24), ("point", 24), ("point", 13), ("point", 13)]
    dsts = [("point", 18), ("point", 18), ("point", 7), ("point", 7)]
    for perm in itertools.permutations(range(4)):
        for order in itertools.permutations(range(4)):
            pairs = [(srcs[i], dsts[perm[i]]) for i in order]
            alt = [Transfer(Color.WHITE, a, b, "move") for a, b in _realize(pairs, _Heights(white, black), Color.WHITE)]
            assert best <= travel_mm(alt, geom, start) + 1e-6


# ---------------------------------------------------------------------- on the simulated rig
@pytest.fixture(scope="module")
def rig():
    return build_sim_rig(seed=0)


def test_robot_plays_its_moves_on_the_simulated_table(rig):
    world, geom = rig.world, rig.geom
    white, black = INITIAL_SIDE, INITIAL_SIDE
    world.set_position(white, black, sloppiness=1.5)
    ex = Executor(rig.manip, oracle_observer(world, 0.3), place_tol=3.0)
    pos = Position(white, black)
    for dice, text in (((3, 1), "8/5 6/5"),):
        play = parse_play(pos, *dice, text)
        results = ex.run(plan_play(white, black, Color.WHITE, play, geom))
        white, black = play.result.me, play.result.opp
        pos = play.result
    w, b, problems = world.counts()
    assert tuple(w) == tuple(white) and tuple(b) == tuple(black)
    assert not problems["outside"] and not problems["tilted"]
    assert all(r.final_error <= 3.0 for r in results)
    assert world.slot_error(results[0].transfer.dst, Color.WHITE) < 3.0


def test_robot_hits_and_stacks(rig):
    world, geom = rig.world, rig.geom
    white = side({24: 2, 13: 5, 8: 3, 6: 5})
    black = side({7: 1, 24: 2, 13: 5, 8: 2, 6: 5})
    world.set_position(white, black)
    play = parse_play(Position(white, black), 6, 5, "24/18*/13")
    Executor(rig.manip, oracle_observer(world, 0.3)).run(plan_play(white, black, Color.WHITE, play, geom))
    w, b, problems = world.counts()
    assert tuple(w) == tuple(play.result.me) and tuple(b) == tuple(play.result.opp)
    assert b[24] == 1 and not problems["tilted"]


def test_the_cube_is_in_nobodys_way(rig):
    """The doubling cube is on the bar with the checkers that get hit. It used to overlap
    the first one, and nothing in here noticed because you could put a checker through it."""
    world, geom = rig.world, rig.geom
    world.set_position([0] * 25, [0] * 25)
    for where in ("centre", "robot", "human"):
        world.cube.pos = np.array([*geom.cube_pose(where).xy(), 0.0])
        for color in (Color.WHITE, Color.BLACK):
            for k in range(3):
                xy = geom.pose(Slot(Place.BAR, int(color), k, color)).xy()
                assert world._support(xy, None) == (0.0, False), (where, color, k)
                assert np.linalg.norm(world._cube_overlap(xy + [0.0, 4.0])) == 0
    cube = geom.cube_pose("centre").xy()
    world.cube.pos = np.array([*cube, 0.0])
    assert world._support(cube + [0.0, 27.0], None)[1]  # on its edge, so it leans


def test_dice_down_the_tower_and_cube(rig):
    world = rig.world
    world.set_dice([1, 1])
    before = [d.uid for d in world.dice]
    n = rig.manip.roll_dice([d.pos[:2].copy() for d in world.dice])
    assert n == 2 and sum(e.startswith("tumble") for e in world.events) >= 2
    assert [d.uid for d in world.dice] == before
    x0, y0, x1, y1 = rig.geom.dice_tray()
    assert all(x0 <= d.pos[0] <= x1 and y0 <= d.pos[1] <= y1 for d in world.dice)
    world.cube.pos = np.array([*rig.geom.cube_pose("centre").xy(), 0.0])
    assert rig.manip.move_cube("centre", "human")
    assert np.linalg.norm(world.cube.pos[:2] - rig.geom.cube_pose("human").xy()) < 3.0


def test_calibrated_rig_heights(rig):
    """Without a pressure sensor there's nothing to probe with, and the touch-off and the
    sag fit have to do."""
    assert rig.model is not None and not rig.run.z_commanded and rig.ctl.gravity is not None
    probed = build_sim_rig(seed=2, sensor=True)
    assert len(probed.run.z_commanded) >= 10


def test_executor_keeps_the_transfer_it_failed(rig):
    """A failed pick still shows up in the executor's results (for the pick success
    rate), with how many tries it took."""
    from robotgammon.manip.planner import Transfer
    from robotgammon.manip.primitives import ManipulationError
    from robotgammon.rig.geometry import Slot

    class Butterfingers:
        def __init__(self, m):
            self.m = m
            self.geom, self.h = m.geom, m.h

        def pick(self, xy, z):
            return False

        def place(self, xy, z):
            pass

        def park(self):
            pass

    geom = rig.geom
    rig.world.set_position(INITIAL_SIDE, INITIAL_SIDE)
    t = Transfer(geom.robot_color, Slot(Place.POINT, 24, 1), Slot(Place.POINT, 23, 0), "move")
    ex = Executor(Butterfingers(rig.manip), max_attempts=3)
    with pytest.raises(ManipulationError):
        ex.run([t])
    assert len(ex.results) == 1 and not ex.results[0].ok and ex.results[0].attempts == 3
    assert ex.results[0].target_xy is None


def _spy_on_sends(rig, monkeypatch):
    sent = []
    orig = rig.ctl.send

    def spy(p, pitch, gripper=None, adapt=False):
        sent.append(np.asarray(p, float)[:3].copy())
        return orig(p, pitch, gripper, adapt)

    monkeypatch.setattr(rig.ctl, "send", spy)
    return sent


def tower_crossings(geom, sent, hanging: float) -> list:
    """Commanded points that would put the tool, or `hanging` mm of what it carries,
    into the dice tower. Straight over the funnel opening, going down to let go, is
    fine; anywhere else over the tower the carried die must clear the rim."""
    from robotgammon.rig.scad import footprints

    x0, y0, x1, y1 = footprints(geom.cfg)["dice_tower"]
    m = geom.tower_mouth()
    bad = []
    for p in sent:
        if not (x0 - 5 <= p[0] <= x1 + 5 and y0 - 5 <= p[1] <= y1 + 5):
            continue
        over_mouth = abs(p[0] - m.x) < 20 and abs(p[1] - m.y) < 20
        low = p[2] < m.z + 0.5 if over_mouth else p[2] - hanging < m.z + 0.5
        if low:
            bad.append(tuple(np.round(p, 1)))
    return bad


def test_dice_go_over_the_tower_not_through_it(rig, monkeypatch):
    """The tower is the tallest thing on the table and the die hangs below the cup.
    Going in, the die must clear the rim until it's over the funnel; coming out, the cup
    must rise before it moves off (it used to "lift" to the safe height, which from up
    there meant straight down into the tower)."""
    world = rig.world
    world.set_dice([2, 5])
    sent = _spy_on_sends(rig, monkeypatch)
    n = rig.manip.roll_dice([d.pos[:2].copy() for d in world.dice])
    rig.ctl.park()
    assert n == 2 and sent
    assert tower_crossings(rig.geom, sent, hanging=float(rig.geom.fixtures["die_size"])) == []
