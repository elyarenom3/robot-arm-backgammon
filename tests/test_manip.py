import numpy as np
import pytest

from robotgammon.core.notation import parse_play
from robotgammon.core.position import INITIAL_SIDE, Color, Position
from robotgammon.manip.executor import Executor
from robotgammon.manip.planner import plan_play, travel_mm
from robotgammon.rig.config import RigConfig
from robotgammon.rig.geometry import BoardGeometry, Place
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
    assert rig.model is not None and len(rig.run.z_commanded) >= 10


def test_executor_keeps_the_transfer_it_failed(rig):
    """A failed pick still shows up in the executor's results (for the pick success
    rate), with how many tries it took."""
    from robotgammon.manip.planner import Transfer
    from robotgammon.manip.primitives import ManipulationError
    from robotgammon.rig.geometry import Slot

    class Butterfingers:
        def __init__(self, m):
            self.m = m
            self.geom = m.geom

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
