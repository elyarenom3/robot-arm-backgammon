import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from conftest import needs_gnubg

from robotgammon.core import Position, legal_plays
from robotgammon.core.sampling import random_positions
from robotgammon.engine import CubeContext, Probabilities, make_engine
from robotgammon.engine.bearoff import OneSidedBearoff
from robotgammon.engine.cube import (
    match_cube_decision,
    money_cube_decision,
    money_cubeful_equity,
    money_live_equity,
)
from robotgammon.engine.simple import HeuristicEngine, heuristic_probs
from robotgammon.engine.wildbg import WildbgEngine, position_params


# ------------------------------------------------------------------ probabilities
def test_probability_flip_and_equity():
    p = Probabilities(0.6, 0.2, 0.01, 0.1, 0.005)
    assert p.flip().flip() == p
    assert p.equity == pytest.approx(-p.flip().equity)
    assert Probabilities.certain(2, True).equity == 2.0
    assert Probabilities.certain(3, False).equity == -3.0


# ------------------------------------------------------------------ Janowski cube
def test_live_cube_hits_the_textbook_points():
    # No gammons: W = L = 1, so the live-cube take point is 0.2 and the cash point 0.8
    # (0.25 is the dead-cube take point), with equities -1 and +1 there.
    for owner in ("centre", "me", "opp"):
        assert money_live_equity(Probabilities(0.0), owner) == pytest.approx(-1.0)
        assert money_live_equity(Probabilities(1.0), owner) == pytest.approx(1.0)
    assert money_live_equity(Probabilities(0.2), "centre") == pytest.approx(-1.0)
    assert money_live_equity(Probabilities(0.8), "centre") == pytest.approx(1.0)
    assert money_live_equity(Probabilities(0.5), "centre") == pytest.approx(0.0)


def test_money_cube_decisions_follow_win_chance():
    ctx = CubeContext()
    low = money_cube_decision(Probabilities(0.55), ctx)
    mid = money_cube_decision(Probabilities(0.72), ctx)
    high = money_cube_decision(Probabilities(0.90), ctx)
    assert not low.should_double
    assert mid.should_double and mid.should_take
    assert high.should_double and not high.should_take
    # Cubeful equity is monotone in win chance.
    eqs = [money_cubeful_equity(Probabilities(p), "centre") for p in np.linspace(0, 1, 21)]
    assert all(b >= a - 1e-12 for a, b in zip(eqs, eqs[1:]))


def test_match_cube_respects_crawford_and_dead_cube():
    ctx = CubeContext(match_length=5, my_score=0, opp_score=4, crawford=True)
    assert not match_cube_decision(Probabilities(0.8), ctx).should_double
    ctx = CubeContext(match_length=5, my_score=3, opp_score=0, cube=2, owner="me")
    assert not match_cube_decision(Probabilities(0.8), ctx).should_double
    ctx = CubeContext(match_length=7)
    d = match_cube_decision(Probabilities(0.78, 0.1, 0.0, 0.05, 0.0), ctx)
    assert d.should_double


def test_post_crawford_trailer_should_double():
    ctx = CubeContext(match_length=5, my_score=1, opp_score=4, crawford_played=True)
    d = match_cube_decision(Probabilities(0.45), ctx)
    assert d.should_double and d.should_take


# ------------------------------------------------------------------ bear-off database
def test_bearoff_small_table_is_sane():
    db = OneSidedBearoff.build(6)
    assert db.mean[db.index[(0,) * 6]] == 0
    assert db.mean[db.index[(1, 0, 0, 0, 0, 0)]] == pytest.approx(1.0)
    assert db.mean[db.index[(0, 0, 0, 0, 0, 1)]] == pytest.approx(1.25)
    for row in db.dist:
        assert row.sum() == pytest.approx(1.0)
    me = (2, 2, 0, 0, 0, 0) + (0,) * 19
    opp = (0, 0, 0, 0, 3, 3) + (0,) * 19
    p = db.race_probabilities(me, opp)
    assert p.win > 0.9


def test_bearoff_roundtrip(tmp_path):
    db = OneSidedBearoff.build(4)
    db.save(tmp_path / "b.npz")
    db2 = OneSidedBearoff.load(tmp_path / "b.npz")
    assert np.allclose(db.dist, db2.dist, atol=1e-6)


# ------------------------------------------------------------------ heuristic engine
def test_heuristic_prefers_making_points():
    eng = HeuristicEngine()
    best = eng.best_play(Position.initial(), (3, 1))
    assert str(best.play) == "8/5 6/5"
    assert 0.0 < heuristic_probs(Position.initial()).win < 1.0


def test_engines_rank_every_legal_play():
    for spec in ("heuristic", "random"):
        eng = make_engine(spec)
        for pos in random_positions(20, seed=2):
            ranked = eng.rank_plays(pos, (5, 2))
            assert {m.play.result for m in ranked} == {p.result for p in legal_plays(pos, 5, 2)}


# ------------------------------------------------------------------ wildbg client
class _FakeWildbg(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        q = {k: int(v[0]) for k, v in parse_qs(url.query).items()}
        type(self).last = q
        probs = {"win": 0.55, "winG": 0.15, "winBg": 0.01, "loseG": 0.12, "loseBg": 0.01}
        if url.path == "/move":
            body = {"moves": [
                {"play": [{"from": 8, "to": 5}, {"from": 6, "to": 5}], "probabilities": probs},
                {"play": [{"from": 24, "to": 21}, {"from": 21, "to": 20}], "probabilities": {**probs, "win": 0.5}},
            ]}
        else:
            body = {"cube": {"double": False, "accept": True, "equityCubeless": 0.1,
                             "equityNoDouble": 0.12, "equityDoubleTake": -0.2}, "probabilities": probs}
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_wildbg():
    srv = HTTPServer(("127.0.0.1", 0), _FakeWildbg)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_wildbg_position_encoding():
    params = position_params(Position.initial())
    assert params == {"p24": 2, "p19": -5, "p17": -3, "p13": 5, "p12": -5, "p8": 3, "p6": 5, "p1": -2}
    pos = Position.from_points({25: 1, 6: 14}, {25: 2, 6: 13})
    params = position_params(pos)
    assert params["p25"] == 1 and params["p0"] == -2


def test_wildbg_client_parses_moves_and_cube(fake_wildbg):
    eng = WildbgEngine(fake_wildbg)
    ranked = eng.rank_plays(Position.initial(), (3, 1))
    assert str(ranked[0].play) == "8/5 6/5"
    assert _FakeWildbg.last["die1"] == 3 and _FakeWildbg.last["p24"] == 2
    d = eng.cube_decision(Position.initial(), CubeContext())
    assert not d.should_double and d.should_take


# ------------------------------------------------------------------ gnubg engine
@needs_gnubg
@pytest.mark.gnubg
def test_gnubg_engine_basics():
    from robotgammon.engine.gnubg_engine import GnubgEngine, GnubgSettings

    eng = GnubgEngine(GnubgSettings(checker_plies=0, cube_plies=0))
    best = eng.best_play(Position.initial(), (3, 1))
    assert str(best.play) == "8/5 6/5"
    p = eng.evaluate(Position.initial())
    assert 0.45 < p.win < 0.6
    d = eng.cube_decision(Position.initial(), CubeContext())
    assert not d.should_double
    for pos in random_positions(10, seed=8):
        ranked = eng.rank_plays(pos, (6, 4))
        assert {m.play.result for m in ranked} == {pl.result for pl in legal_plays(pos, 6, 4)}
        assert all(a.equity >= b.equity - 1e-9 for a, b in zip(ranked, ranked[1:]))


@needs_gnubg
@pytest.mark.gnubg
def test_janowski_agrees_with_gnubg_on_clear_cube_actions():
    """My cubeless-to-cubeful conversion should agree with gnubg on clear decisions."""
    from robotgammon.engine.cube import cube_decision_from_probs
    from robotgammon.engine.gnubg_engine import GnubgEngine, GnubgSettings

    eng = GnubgEngine(GnubgSettings(checker_plies=0, cube_plies=0))
    agree = total = 0
    for pos in random_positions(300, seed=21):
        if pos.is_race():
            continue
        g = eng.cube_decision(pos, CubeContext())
        mine = cube_decision_from_probs(eng.evaluate(pos), CubeContext(), pos)
        if abs(g.no_double - min(g.double_take, g.double_pass)) < 0.1:
            continue  # close decisions are where Janowski and gnubg legitimately differ
        total += 1
        agree += (g.should_double == mine.should_double) and (
            not g.should_double or g.should_take == mine.should_take
        )
    assert total > 50
    assert agree / total > 0.85
