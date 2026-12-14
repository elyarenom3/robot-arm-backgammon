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
    blind = BoardStateEstimator(geom, ConfusionModel({k: 0.49 for k in ("point", "bar", "off")},
                                                     {k: 0.6 for k in ("point", "bar", "off")}, 0.3))
    e = blind.after_roll(pos.me, pos.opp, Color.WHITE, (6, 5), obs, equities=equities, temperature=0.05)
    assert (e.best.white, e.best.black) == (favourite.result.me, favourite.result.opp)


def test_resync_and_confusion_fit():
    geom = BoardGeometry(RigConfig.load())
    est = BoardStateEstimator(geom, ConfusionModel())
    obs = Observation(dict(visible_counts(INITIAL_SIDE, INITIAL_SIDE, geom)))
    w, b, ambiguous = est.resync(obs)
    assert (w, b) == (INITIAL_SIDE, INITIAL_SIDE) and not ambiguous
    pairs = [("point", (2, 0), (2, 0))] * 90 + [("point", (2, 0), (1, 0))] * 10
    fitted = ConfusionModel.fit(pairs)
    assert 0.02 < fitted.p_miss["point"] < 0.06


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
    xy = per.locate(slot, Color.WHITE)
    true = w.find_checker(slot, Color.WHITE)
    assert xy is not None and np.linalg.norm(xy - true.pos[:2]) < 2.5
