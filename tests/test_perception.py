import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import needs_cv2

from robotgammon.core.moves import legal_plays
from robotgammon.core.position import INITIAL_SIDE, Color, Position
from robotgammon.core.sampling import random_positions
from robotgammon.perception.board_state import (
    BoardStateEstimator,
    ConfusionModel,
    Observation,
    visible_counts,
)
from robotgammon.perception.detect import Detection
from robotgammon.rig.config import RigConfig
from robotgammon.rig.geometry import BoardGeometry, Place, Slot

pytestmark = needs_cv2


@pytest.fixture(scope="module")
def scene():
    from robotgammon.perception.pipeline import Perception
    from robotgammon.perception.render import Renderer
    from robotgammon.sim.rig import build_sim_rig

    rig = build_sim_rig(seed=0, calibrate_arm=False)
    rig.ctl.park()
    r = Renderer(rig.geom)
    return rig, r, Perception(rig.geom, r.cam, use_cnn=False)


def _visible_truth(world):
    return [c for c in world.checkers
            if not any(o is not c and o.pos[2] > c.pos[2] and np.linalg.norm(o.pos[:2] - c.pos[:2]) < 10 for o in world.checkers)]


def test_camera_pose_from_rendered_markers(scene):
    from robotgammon.calibration.camera import BoardCamera

    rig, r, _ = scene
    rig.world.set_position(INITIAL_SIDE, INITIAL_SIDE)
    img = r.render(rig.world.snapshot(), rng=np.random.default_rng(0))
    fid = rig.cfg["fiducials"]
    cam = BoardCamera.from_markers(img, r.cam.intr, {int(k): v for k, v in fid["markers"].items()}, float(fid["marker_size"]))
    assert cam is not None and cam.markers_used == 4
    assert np.linalg.norm(cam.center_board() - r.cam.center_board()) < 10.0


def test_detector_on_randomised_renders(scene):
    from robotgammon.perception.render import RenderStyle

    rig, r, per = scene
    rng = np.random.default_rng(5)
    n_true = n_found = colour_err = false = 0
    for _i, pos in enumerate(random_positions(6, seed=11)):
        rig.world.set_position(pos.me, pos.opp, sloppiness=2.0)
        img = r.render(rig.world.snapshot(), RenderStyle.randomize(rng), rng)
        dets = per.board(img).detections
        truth = _visible_truth(rig.world)
        used = set()
        for c in truth:
            cand = [(np.hypot(d.x - c.pos[0], d.y - c.pos[1]), j) for j, d in enumerate(dets) if j not in used]
            if cand and min(cand)[0] < 8:
                j = min(cand)[1]
                used.add(j)
                n_found += 1
                colour_err += dets[j].color is not c.color
        false += len(dets) - len(used)
        n_true += len(truth)
    assert n_found / n_true > 0.95
    assert colour_err == 0 and false <= 2


def test_black_checkers_get_a_second_look(scene):
    """On the bar and among other black ones there's hardly any rim to see."""
    from robotgammon.perception.detect import CheckerDetector, DetectorParams
    from robotgammon.perception.render import RenderStyle

    rig, r, _ = scene
    g = rig.geom
    both = CheckerDetector(g, r.cam)
    rim_only = CheckerDetector(g, r.cam, DetectorParams(disc_fill=2.0))
    white, black = [0] * 25, [0] * 25
    white[5], white[7], white[12] = 5, 5, 5
    black[2], black[3], black[4], black[24] = 5, 4, 4, 2  # three points side by side, and two on the bar
    rng = np.random.default_rng(1)
    missed = {both: 0, rim_only: 0}
    for _ in range(6):
        style = RenderStyle.randomize(rng)
        rig.world.set_position(tuple(white), tuple(black), sloppiness=2.0)
        img = r.render(rig.world.snapshot(), style, rng)
        truth = [c for c in _visible_truth(rig.world) if c.color is Color.BLACK]
        for det in (both, rim_only):
            found = [d for d in det.detect(img) if d.color is Color.BLACK]
            assert len(found) <= len(truth)
            missed[det] += sum(all(np.hypot(d.x - c.pos[0], d.y - c.pos[1]) > 9 for d in found) for c in truth)
        rig.world.set_position(tuple(white), tuple(black[:24] + [0]), sloppiness=2.0)
        empty = both.detect(r.render(rig.world.snapshot(), style, rng))
        assert not [d for d in empty if d.region[0] == "bar"]
    assert missed[both] <= 1 and missed[rim_only] > 5


def test_white_and_black_are_told_apart_in_any_light(scene):
    from dataclasses import replace

    from robotgammon.perception.detect import CheckerDetector
    from robotgammon.perception.render import RenderStyle

    rig, r, _ = scene
    rng = np.random.default_rng(4)
    rig.world.set_position(INITIAL_SIDE, INITIAL_SIDE, sloppiness=2.0)
    truth = _visible_truth(rig.world)
    for gain in (0.6, 0.8, 1.3):  # at 0.6 the white ones are darker than the line I start from
        det = CheckerDetector(rig.geom, r.cam)
        found = det.detect(r.render(rig.world.snapshot(), replace(RenderStyle(), gain=gain, vignette=0.3), rng))
        assert len(found) > 0.9 * len(truth)
        for d in found:
            near = min(truth, key=lambda c: np.hypot(d.x - c.pos[0], d.y - c.pos[1]))
            assert d.color is near.color
    # With only one kind left there's nothing to compare, so the line stays where it was.
    line = det.white_l
    rig.world.set_position(INITIAL_SIDE, (0,) * 25, sloppiness=2.0)
    rig.world.checkers = [c for c in rig.world.checkers if c.color is Color.WHITE]
    assert all(d.color is Color.WHITE for d in det.detect(r.render(rig.world.snapshot(), RenderStyle(), rng)))
    assert det.white_l == line


def test_map_estimate_from_rendered_image(scene):
    from robotgammon.perception.render import RenderStyle

    rig, r, per = scene
    rng = np.random.default_rng(3)
    right = total = 0
    for pos in random_positions(8, seed=21):
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        plays = legal_plays(pos, d1, d2)
        if len(plays) < 2:
            continue
        play = plays[int(rng.integers(len(plays)))]
        rig.world.set_position(play.result.me, play.result.opp, sloppiness=2.5)
        img = r.render(rig.world.snapshot(), RenderStyle.randomize(rng), rng)
        est = per.estimator.after_roll(pos.me, pos.opp, Color.WHITE, (d1, d2), per.board(img).observation)
        total += 1
        right += (est.best.white, est.best.black) == (play.result.me, play.result.opp)
    assert total >= 5 and right >= total - 1


def test_partial_and_unchanged_are_not_mistaken_for_moves():
    geom = BoardGeometry(RigConfig.load())
    est = BoardStateEstimator(geom, ConfusionModel())
    pos = Position(INITIAL_SIDE, INITIAL_SIDE)
    obs = Observation(dict(visible_counts(pos.me, pos.opp, geom)))
    e = est.after_roll(pos.me, pos.opp, Color.WHITE, (6, 5), obs)
    assert e.best.label == "unchanged" and e.confidence > 0.9
    half = list(pos.me)
    half[23] -= 1
    half[17] += 1  # 24/18 done, the 5 not played yet
    obs = Observation(dict(visible_counts(tuple(half), pos.opp, geom)))
    e = est.after_roll(pos.me, pos.opp, Color.WHITE, (6, 5), obs)
    assert e.best.label == "partial"


def test_engine_prior_matters_only_when_vision_is_weak():
    """When tracking, two legal plays essentially never look identical from above (I
    searched thousands of stacky positions for a pair and found none), so the image
    decides. The engine prior is for when the image is poor (hands, glare)."""
    geom = BoardGeometry(RigConfig.load())
    pos = Position(INITIAL_SIDE, INITIAL_SIDE)
    plays = legal_plays(pos, 6, 5)
    seen = next(pl for pl in plays if pl.result != plays[0].result)
    favourite = plays[0]
    obs = Observation(dict(visible_counts(seen.result.me, seen.result.opp, geom)))
    equities = {pl.result: (0.5 if pl is favourite else -0.5) for pl in plays}
    good = BoardStateEstimator(geom, ConfusionModel())
    e = good.after_roll(pos.me, pos.opp, Color.WHITE, (6, 5), obs, equities=equities)
    assert (e.best.white, e.best.black) == (seen.result.me, seen.result.opp)
    blind = BoardStateEstimator(geom, ConfusionModel({k: (0.49, 0.49) for k in ("point", "bar", "off")},
                                                     {k: 0.6 for k in ("point", "bar", "off")}, 0.3))
    e = blind.after_roll(pos.me, pos.opp, Color.WHITE, (6, 5), obs, equities=equities, temperature=0.05)
    assert (e.best.white, e.best.black) == (favourite.result.me, favourite.result.opp)


def test_resync_and_confusion_fit():
    geom = BoardGeometry(RigConfig.load())
    est = BoardStateEstimator(geom, ConfusionModel())
    obs = Observation(dict(visible_counts(INITIAL_SIDE, INITIAL_SIDE, geom)))
    w, b, ambiguous = est.resync(obs)
    assert (w, b) == (INITIAL_SIDE, INITIAL_SIDE) and not ambiguous
    pairs = [("point", (2, 2), (2, 2))] * 90 + [("point", (2, 2), (2, 1))] * 10
    fitted = ConfusionModel.fit(pairs)
    white, black = fitted.p_miss["point"]
    assert white == 0.01 and 0.04 < black < 0.06  # never as sure as the pictures make it look
    # So a black checker I can't see is likelier than a white one I can't see.
    assert fitted.loglik("point", (0, 2), (0, 1)) > fitted.loglik("point", (2, 0), (1, 0)) + 1
    again = ConfusionModel.from_dict(json.loads(json.dumps(fitted.to_dict())))
    assert again.p_miss == fitted.p_miss
    old = ConfusionModel.from_dict({**fitted.to_dict(), "p_miss": {"point": 0.02}})  # one rate for both
    assert old.p_miss["point"] == (0.02, 0.02)


def test_dice_and_cube_readers(scene):
    from robotgammon.perception.render import RenderStyle

    rig, r, per = scene
    w = rig.world
    w.set_position(INITIAL_SIDE, INITIAL_SIDE)
    w.set_dice([1, 1])
    rng = np.random.default_rng(9)
    right = wrong = 0
    for i in range(12):
        w.human_roll()
        for d in w.dice:
            d.cocked = False
        w.cube.value = (2, 4, 8)[i % 3]
        w.cube.pos = np.array([*rig.geom.cube_pose(("robot", "human", "centre")[i % 3]).xy(), 0.0])
        img = r.render(w.snapshot(), RenderStyle.randomize(rng) if i % 2 else RenderStyle(), rng)
        reading = per.dice(img)
        truth = [d.value for d in sorted(w.dice, key=lambda d: d.pos[0])]
        if reading.ok:
            right += reading.values == truth
            wrong += reading.values != truth
        cube = per.cube(img)
        assert cube is not None and cube.value == w.cube.value and cube.where == ("robot", "human", "centre")[i % 3]
    assert wrong == 0 and right >= 8


def _die(xy, yaw, value):
    return {"value": int(value), "pos": np.array([xy[0], xy[1], 0.0]), "yaw": float(yaw), "cocked": False, "uid": 0}


def test_template_reader_knows_a_six_both_ways_round(scene):
    from robotgammon.perception.dice import DiceReader

    rig, r, _ = scene
    reader = DiceReader(rig.geom, r.cam)
    rig.world.set_position([0] * 25, [0] * 25)
    snap = rig.world.snapshot()
    rng = np.random.default_rng(2)
    for yaw in np.linspace(0, np.pi / 2, 7):
        snap["dice"] = [_die((100.0, -140.0), yaw, 6)]
        got = reader.read(r.render(snap, rng=rng)).dice
        assert len(got) == 1 and got[0].value == 6 and not got[0].cocked, yaw


def test_touching_dice_are_split_and_read(scene):
    """Dice that come to rest against each other make one blob; it has to come back
    as two dice, read right, or (at worst) as a reroll, never as a wrong roll."""
    from robotgammon.perception.dice import DiceReader

    rig, r, _ = scene
    reader = DiceReader(rig.geom, r.cam)
    rig.world.set_position([0] * 25, [0] * 25)
    snap = rig.world.snapshot()
    rng = np.random.default_rng(7)
    s = float(rig.geom.fixtures["die_size"])
    right = flagged = 0
    for yaw_a, yaw_b, gap, (va, vb) in [(0.0, 0.0, 0.3, (6, 2)), (0.785, 0.785, 0.3, (5, 6)), (0.3, 1.1, 2.0, (3, 4)),
                                        (0.2, 0.2, 0.5, (1, 6)), (1.0, 0.4, 3.0, (6, 6)), (0.6, 0.0, 4.0, (2, 5))]:
        half = s / 2 * (abs(np.cos(yaw_a)) + abs(np.sin(yaw_a)))
        half_b = s / 2 * (abs(np.cos(yaw_b)) + abs(np.sin(yaw_b)))
        a = (85.0, -140.0)
        b = (a[0] + half + half_b + gap, -140.0)
        snap["dice"] = [_die(a, yaw_a, va), _die(b, yaw_b, vb)]
        got = reader.read(r.render(snap, rng=rng)).dice
        assert len(got) == 2
        if any(d.cocked for d in got):
            flagged += 1
            continue
        assert [d.value for d in got] == [va, vb]
        assert max(np.hypot(d.xy[0] - t[0], d.xy[1] - t[1]) for d, t in zip(got, (a, b))) < 1.5
        right += 1
    assert right >= 5


def test_dice_cnn_reads_flat_and_flags_cocked(scene):
    pytest.importorskip("torch")
    from robotgammon.perception.learned import DiceCNNReader
    from robotgammon.perception.render import RenderStyle

    rig, r, per = scene
    cnn = DiceCNNReader.load(per.dice_reader)
    if cnn is None:
        pytest.skip("no trained dice model in the package")
    w = rig.world
    w.set_position(INITIAL_SIDE, INITIAL_SIDE)
    w.set_dice([1, 1])
    rng = np.random.default_rng(31)
    flat_right = flat_wrong = cocked_caught = cocked_total = 0
    for i in range(16):
        w.human_roll()
        for j, d in enumerate(w.dice):
            d.cocked = i % 4 == 3 and j == 0
        img = r.render(w.snapshot(), RenderStyle.randomize(rng), rng)
        reading = cnn.read(img)
        if i % 4 == 3:
            cocked_total += 1
            cocked_caught += reading.any_cocked
            continue
        truth = [d.value for d in sorted(w.dice, key=lambda d: d.pos[0])]
        if reading.ok:
            flat_right += reading.values == truth
            flat_wrong += reading.values != truth
    assert flat_wrong == 0 and flat_right >= 10
    assert cocked_caught >= cocked_total - 1


def test_hand_watcher_blocks_paths_near_a_hand(scene):
    rig, r, per = scene
    w = rig.world
    w.set_position(INITIAL_SIDE, INITIAL_SIDE)
    w.hands = []
    rng = np.random.default_rng(0)
    per.hands.set_background(r.render(w.snapshot(), rng=rng, draw_arm=False))
    w.hands = [np.array([[300.0, 240.0], [360.0, 230.0], [385.0, 300.0], [320.0, 330.0]])]
    regions = per.hands.regions(r.render(w.snapshot(), rng=rng, draw_arm=False))
    assert regions
    assert not per.hands.path_clear(np.array([[200.0, 200.0], [330.0, 280.0]]), regions)
    assert per.hands.path_clear(np.array([[40.0, 40.0], [60.0, 60.0]]), regions)


def test_locate_corrects_for_stack_height(scene):
    rig, r, per = scene
    w = rig.world
    me = list(INITIAL_SIDE)
    me[5] = 7  # seven on the six point: two on the second layer
    me[12] = 3
    w.set_position(tuple(me), INITIAL_SIDE)
    img = r.render(w.snapshot(), rng=np.random.default_rng(1))
    per.board(img)
    slot = Slot(Place.POINT, 6, 6, Color.WHITE)  # second layer
    top = per.locate(slot, Color.WHITE)
    true = w.find_checker(slot, Color.WHITE)
    assert top is not None and np.linalg.norm(top[:2] - true.pos[:2]) < 2.5
    assert top[2] == pytest.approx(true.top)


def test_a_checker_left_anywhere_on_the_bar_is_found(scene):
    """People don't know about my slots on the bar. Mine get matched to the slots they're
    near, and the rest fill the empty slots, nearest the middle first. The slots in use are
    the first ones, as many as there are checkers."""
    rig, r, per = scene
    g = rig.geom
    x = g.bar_x

    def view(*at):
        return SimpleNamespace(detections=[Detection(px, py, p, 1.0) for px, py, p in at])

    def find(k, v, near=None):
        top = per.locate(Slot(Place.BAR, 0, k, Color.WHITE), Color.WHITE, v, near=near)
        if top is not None:
            assert top[2] == pytest.approx(g.ct)
        return None if top is None else top[:2]

    far = view((x + 2, 260.0, 1.0), (x, 227.0, 0.0), (g.point_x(7), 150.0, 1.0))
    assert find(0, far) == pytest.approx([x + 2, 260.0])
    second, third = (g.pose(Slot(Place.BAR, 0, k, Color.WHITE)) for k in (1, 2))
    both = view((x, 330.0, 1.0), (second.x, second.y + 4, 1.0))
    assert find(1, both) == pytest.approx([second.x, second.y + 4])
    assert find(0, both) == pytest.approx([x, 330.0])
    assert find(0, both, near=[x, 325.0]) == pytest.approx([x, 330.0])
    assert find(0, view((g.point_x(7), 150.0, 1.0))) is None  # that one isn't on the bar
    for s in (second, third):  # the only one there is, even if it's near another slot
        assert find(0, view((s.x, s.y + 3, 1.0))) == pytest.approx([s.x, s.y + 3])
    ends = view((x, second.y, 1.0), (x, third.y, 1.0))
    assert {round(float(find(k, ends)[1])) for k in (0, 1)} == {round(second.y), round(third.y)}
    between = (second.y + third.y) / 2
    two = view((x, between, 1.0), (x, 270.0, 1.0), (x, 310.0, 1.0))
    assert sorted(float(find(k, two)[1]) for k in range(3)) == pytest.approx([between, 270.0, 310.0])
    # Five of them lying side by side: more than I have slots, but none of them stacked.
    ys = [35.0, 80.0, 116.0, 260.0, 330.0]
    five = view(*((x, y, 1.0) for y in ys))
    assert sorted(float(find(k, five)[1]) for k in range(5)) == pytest.approx(ys)


def test_one_more_on_the_bar_than_i_can_see_is_on_top_of_another(scene):
    rig, r, per = scene
    g = rig.geom
    v = SimpleNamespace(detections=[Detection(g.bar_x, 280.0, 1.0, 1.0)])
    heights = [per.locate(Slot(Place.BAR, 0, k, Color.WHITE), Color.WHITE, v)[2] for k in (0, 1, 2)]
    assert heights == pytest.approx([g.ct, 2 * g.ct, 3 * g.ct])


def test_a_checker_is_where_its_top_is_not_its_near_wall():
    """Off to the side the camera sees a checker's wall too, and on a black one the edge
    that stands out there is the bottom rim. Taking that for the top pulls the checker
    towards the camera, a few millimetres at the edges of the board."""
    from robotgammon.perception.detect import CheckerDetector
    from robotgammon.perception.render import Renderer
    from robotgammon.sim.rig import build_sim_rig
    from robotgammon.sim.world import Checker

    rig = build_sim_rig(seed=0, calibrate_arm=False)
    rig.ctl.park()
    r = Renderer(rig.geom)
    det = CheckerDetector(rig.geom, r.cam)
    rng = np.random.default_rng(3)
    eye = r.cam.center_board()[:2]
    for color in (Color.WHITE, Color.BLACK):
        out, off = [], []
        for x, y in [(40, 40), (40, 180), (40, 330), (120, 60), (120, 330), (350, 60), (350, 320), (430, 40), (430, 180), (430, 330)]:
            rig.world.checkers = [Checker(color, np.array([x + rng.uniform(-9, 9), y + rng.uniform(-9, 9), 0.0]))]
            p = rig.world.checkers[0].pos[:2]
            seen = min(([d.x, d.y] for d in det.detect(r.render(rig.world.snapshot(), rng=rng))), key=lambda q: np.hypot(*(q - p)))
            away = (p - eye) / np.hypot(*(p - eye))
            out.append(float((seen - p) @ away))
            off.append(float(np.hypot(*(seen - p))))
        assert abs(np.mean(out)) < 0.5, (color, out)
        assert np.median(off) < 0.6, (color, off)
