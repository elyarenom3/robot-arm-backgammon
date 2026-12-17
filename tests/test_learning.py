"""The learned dice skill's leash: whatever the policy does, the dice end up down the
tower, the arm stays in its box, and the fallback kicks in on time."""

import numpy as np
import pytest
from test_manip import _spy_on_sends, tower_crossings

from robotgammon.learning import GatedDiceRoller, ScriptedJawPolicy
from robotgammon.learning.recorder import LeRobotRecorder, features
from robotgammon.learning.skill import JAW_OPEN, JAW_SHUT, TASK
from robotgammon.sim.rig import build_sim_rig


@pytest.fixture(scope="module")
def rig():
    return build_sim_rig(seed=0)


def _place_dice(world, *xys):
    world.set_dice([3] * len(xys))
    for d, xy in zip(world.dice, xys):
        d.pos = np.array([xy[0], xy[1], 0.0])
        d.cocked, d.tilt = False, 0.0


def _locate(world):
    return lambda: [d.pos[:2].copy() for d in world.dice if d is not world.held]


class Hover:
    """Goes and hovers over the tray with the jaw open, and never closes it."""

    def reset(self):
        pass

    def act(self, obs):
        x, y = obs["die_xy"]
        return np.array([x, y, 40.0, np.pi / 2, 0.0, JAW_OPEN], np.float32)


class Butterfingers(ScriptedJawPolicy):
    """Grips the die fine, then lets go of it on the way up."""

    def act(self, obs):
        a = super().act(obs)
        if self.i >= 4 and obs["observation.state"][2] > 50.0:
            a[5] = JAW_OPEN
        return a


class Wild:
    """Asks for places far outside the dice corner, and fast."""

    def __init__(self):
        self.k = 0

    def reset(self):
        self.k = 0

    def act(self, obs):
        self.k += 1
        far = [(900.0, 900.0, 400.0), (-500.0, -800.0, -60.0)][self.k // 20 % 2]
        return np.array([*far, 0.1, 2.0, JAW_SHUT], np.float32)


def test_scripted_jaw_policy_rolls_both_dice(rig, monkeypatch):
    w = rig.world
    _place_dice(w, (112.0, -160.0), (140.0, -150.0))
    sent = _spy_on_sends(rig, monkeypatch)
    roller = GatedDiceRoller(rig.manip, ScriptedJawPolicy(rig.geom, die_size=w.die_size), locate=_locate(w))
    n = roller.roll_dice(_locate(w)())
    s = roller.summary()
    assert n == 2 and s["learned_ok"] == 2 and s["fallbacks"] == 0
    assert all(a.grasped_at is not None and a.grasped_at < 8.0 for a in roller.attempts)
    assert sum(e == "jaw grip die" for e in w.events[-12:]) >= 2
    # The die hangs half its size below the jaw: it must clear the tower too.
    assert tower_crossings(rig.geom, sent, hanging=w.die_size / 2) == []
    # back to normal for the suction moves: jaw shut, nothing in it
    assert rig.ctl.driver.gripper == pytest.approx(JAW_SHUT) and w.held is None


def test_no_grip_in_eight_seconds_means_suction(rig):
    w = rig.world
    _place_dice(w, (100.0, -120.0))
    before = sum(e.startswith("tumble") for e in w.events)
    roller = GatedDiceRoller(rig.manip, Hover(), locate=_locate(w))
    assert roller.roll_dice(_locate(w)()) == 1
    a = roller.attempts[0]
    assert a.outcome == "no_grasp" and a.fallback == "ok"
    assert 8.0 <= a.seconds < 8.2  # simulated arm time: 30 commands a second
    assert sum(e.startswith("tumble") for e in w.events) == before + 1
    assert rig.ctl.driver.gripper == pytest.approx(JAW_SHUT)


def test_a_dropped_die_is_found_again_and_rolled_by_suction(rig):
    w = rig.world
    _place_dice(w, (112.0, -160.0))
    roller = GatedDiceRoller(rig.manip, Butterfingers(rig.geom, die_size=w.die_size), locate=_locate(w))
    assert roller.roll_dice(_locate(w)()) == 1
    a = roller.attempts[0]
    assert a.outcome == "dropped" and a.grasped_at is not None and a.fallback == "ok"


def test_the_policy_stays_in_its_box_and_under_the_speed_limit(rig, monkeypatch):
    w = rig.world
    _place_dice(w, (100.0, -120.0))
    rig.ctl.move_to([100.0, -140.0, 60.0])  # over the tray, where the policy takes over
    roller = GatedDiceRoller(rig.manip, Wild(), locate=_locate(w), grasp_timeout=2.0)
    sent = _spy_on_sends(rig, monkeypatch)
    start = len(sent)
    roller.roll_dice(_locate(w)())
    steps = roller.attempts[0].steps
    policy_sends = np.array(sent[start:start + steps])
    x0, y0, z0, x1, y1, z1 = roller.workspace
    assert (policy_sends[:, 0] >= x0 - 1e-6).all() and (policy_sends[:, 0] <= x1 + 1e-6).all()
    assert (policy_sends[:, 1] >= y0 - 1e-6).all() and (policy_sends[:, 1] <= y1 + 1e-6).all()
    assert (policy_sends[:, 2] >= z0 - 1e-6).all() and (policy_sends[:, 2] <= z1 + 1e-6).all()
    step = rig.ctl.limits.v_max / roller.rate_hz
    assert np.linalg.norm(np.diff(policy_sends, axis=0), axis=1).max() <= step + 1e-6
    assert roller.attempts[0].fallback == "ok"


class FakeDataset:
    """Just enough of LeRobotDataset, checking frames the way it does."""

    def __init__(self, feats):
        self.features = feats
        self.buffer, self.episodes, self.cleared, self.finalized = [], [], 0, False

    def add_frame(self, frame):
        assert frame.pop("task")
        assert set(frame) == set(self.features)
        for k, v in frame.items():
            assert tuple(np.shape(v)) == tuple(self.features[k]["shape"]), k
        self.buffer.append(frame)

    def save_episode(self):
        self.episodes.append(self.buffer)
        self.buffer = []

    def clear_episode_buffer(self):
        self.buffer = []
        self.cleared += 1

    def finalize(self):
        self.finalized = True


def test_successful_attempts_are_recorded_as_episodes(rig):
    w = rig.world
    _place_dice(w, (112.0, -160.0), (100.0, -120.0))
    images = {"overhead": (48, 64)}
    ds = FakeDataset(features(images))
    rec = LeRobotRecorder(images=images, dataset=ds)
    frames = lambda: {"observation.images.overhead": np.full((120, 160, 3), 128, np.uint8)}  # noqa: E731
    roller = GatedDiceRoller(rig.manip, ScriptedJawPolicy(rig.geom, die_size=w.die_size), frames=frames,
                             locate=_locate(w), recorder=rec)
    roller.roll_dice(_locate(w)()[:1])
    roller.policy = Hover()
    roller.roll_dice(_locate(w)()[:1])
    rec.close()
    assert [a.outcome for a in roller.attempts] == ["tower", "no_grasp"]
    # the success is kept, the failure isn't (keep_failures=False)
    assert len(ds.episodes) == 1 and ds.cleared == 1 and ds.finalized
    ep = ds.episodes[0]
    assert len(ep) == roller.attempts[0].steps
    assert ep[0]["observation.images.overhead"].shape == (48, 64, 3)
    acts = np.array([f["action"] for f in ep])
    assert acts[:, 5].max() == pytest.approx(JAW_SHUT) and acts[-1, 5] == pytest.approx(JAW_OPEN)
    assert TASK.startswith("pick up the die")


def test_a_whole_game_becomes_episodes(rig):
    """Every checker move and every roll of a simulated game ends up as an episode,
    labelled with what it was, with one frame per arm command."""
    from robotgammon.learning.recorder import GameRecorder
    from robotgammon.sim.session import make_sim_session, play_sim_match

    mgr, human, table, rig = make_sim_session(seed=2, perception="oracle", rig=rig)
    tasks = []
    ds = FakeDataset(features({}))
    rec = LeRobotRecorder(images={}, dataset=ds)
    real_start = rec.start
    rec.start = lambda task: (tasks.append(task), real_start(task))[1]
    game_rec = GameRecorder(rec, rig.ctl).attach(mgr)
    try:
        play_sim_match(mgr, human, table, length=1)
    finally:
        game_rec.close()
    moved = [t for t in mgr.turns if t.color == "robot" and t.transfers]
    moves = [t for t in tasks if t.startswith("move checkers: ")]
    rolls = [t for t in tasks if t == "roll the dice down the tower"]
    assert len(moves) == len(moved) and moves[0] == f"move checkers: {moved[0].play}"
    assert len(rolls) >= sum(1 for t in mgr.turns if t.color == "robot" and t.dice)
    cocked = sum(1 for t in mgr.throws if t["by"] == "robot" and t["cocked"])  # rolled again, so I don't keep those
    assert rec.dropped == cocked
    assert len(ds.episodes) == len(tasks) - cocked and ds.finalized
    assert all(len(ep) > 10 for ep in ds.episodes)
    # the state is the previous action, so the two line up shifted by one
    ep = ds.episodes[0]
    assert np.allclose(ep[1]["observation.state"], ep[0]["action"])
    assert game_rec._on_send not in rig.ctl.on_send
