import pytest
from conftest import needs_gnubg

from robotgammon.core import Color, GameResult, IllegalMoveError
from robotgammon.core.game import ActionKind, Game, GameError
from robotgammon.core.match import Cube, MatchState
from robotgammon.core.met import MatchEquityTable, computed_met, equity_to_mwc, mwc_to_equity


def test_computed_met_is_consistent():
    met = computed_met(size=11)
    for a in range(1, 12):
        assert met.mwc(a, a) == pytest.approx(0.5, abs=1e-9)
        for b in range(1, 12):
            assert met.mwc(a, b) + met.mwc(b, a) == pytest.approx(1.0, abs=1e-9)
            if b > a:
                assert met.mwc(a, b) > 0.5


def test_met_edge_cases():
    met = computed_met(size=7)
    assert met.mwc(0, 3) == 1.0
    assert met.mwc(3, 0) == 0.0
    assert met.mwc(1, 1) == 0.5
    # post-Crawford: the leader at 1-away is a big favourite
    assert met.mwc(1, 5, crawford_played=True) > 0.8


@needs_gnubg
def test_kazaross_table_loads_and_matches_gnubg(gnubg_module):
    met = MatchEquityTable.default()
    assert "Kazaross" in met.name
    assert met.size == 25
    assert met.mwc(1, 2) == pytest.approx(0.67736, abs=1e-5)  # Crawford game, 1-away vs 2-away
    assert met.mwc(2, 1, crawford_played=True) == pytest.approx(0.48803, abs=1e-5)
    table = gnubg_module.met(5)
    for i in range(5):
        for j in range(5):
            assert met.mwc(i + 1, j + 1) == pytest.approx(table[0][i][j], abs=1e-4)


def test_equity_mwc_conversion_roundtrip():
    for eq in (-1.0, -0.3, 0.0, 0.42, 1.0):
        assert mwc_to_equity(equity_to_mwc(eq, 0.2, 0.7), 0.2, 0.7) == pytest.approx(eq)


def test_crawford_sequence():
    m = MatchState(length=5)
    m.record_game(Color.WHITE, 2)
    assert not m.crawford_game
    m.record_game(Color.WHITE, 2)  # white 4 = 1-away
    assert m.crawford_game and not m.doubling_allowed()
    m.record_game(Color.BLACK, 1)
    assert not m.crawford_game and m.crawford_played and m.doubling_allowed()
    m.record_game(Color.BLACK, 2)
    assert not m.crawford_game  # Crawford only happens once
    m.record_game(Color.WHITE, 1)
    assert m.is_over() and m.winner() is Color.WHITE


def test_jacoby_only_in_money():
    money = MatchState(length=0, jacoby=True)
    assert money.points_for(GameResult.GAMMON, Cube()) == 1
    assert money.points_for(GameResult.GAMMON, Cube(value=2, owner=Color.WHITE)) == 4
    match = MatchState(length=7)
    assert match.points_for(GameResult.BACKGAMMON, Cube()) == 3


def test_cube_ownership_flow():
    c = Cube()
    assert c.can_double(Color.WHITE) and c.can_double(Color.BLACK)
    c.offer(Color.WHITE)
    c.take()
    assert c.value == 2 and c.owner is Color.BLACK
    assert not c.can_double(Color.WHITE)
    with pytest.raises(ValueError):
        c.offer(Color.WHITE)


def test_game_flow_until_drop():
    g = Game(match=MatchState(length=3))
    assert not g.opening_roll(4, 4)
    assert g.opening_roll(3, 1)
    assert g.turn is Color.WHITE and g.dice == (3, 1)
    g.play("8/5 6/5")
    assert g.turn is Color.BLACK and g.dice is None
    g.double()
    g.take()
    assert g.cube.value == 2 and g.cube.owner is Color.WHITE
    g.roll(6, 4)
    g.play(g.legal_plays()[0])
    g.double()
    g.drop()
    assert g.is_over and g.winner is Color.WHITE and g.points == 2
    assert g.match.score[Color.WHITE] == 2
    kinds = [a.kind for a in g.actions]
    assert kinds[:2] == [ActionKind.ROLL, ActionKind.MOVE]
    assert ActionKind.DROP in kinds


def test_game_rejects_out_of_order_actions():
    g = Game()
    with pytest.raises(GameError):
        g.roll(1, 2)
    g.opening_roll(6, 5)
    with pytest.raises(GameError):
        g.double()  # dice already rolled
    with pytest.raises(IllegalMoveError):
        g.play("24/20")


def test_game_ends_with_gammon():
    g = Game(match=MatchState(length=0, jacoby=False))
    # White to bear off its last checker; Black has nothing off.
    g.white = tuple([1] + [0] * 24)
    g.black = tuple([0] * 18 + [15] + [0] * 6)  # black on its 19 = white's 6? keep it in black's outer
    g.opening_roll(2, 1)
    g.play("1/off")
    assert g.is_over and g.winner is Color.WHITE
    assert g.result in (GameResult.GAMMON, GameResult.BACKGAMMON)


def test_game_snapshot_round_trip():
    import json

    from robotgammon.core.snapshot import game_from_dict, game_to_dict
    from robotgammon.engine.simple import HeuristicEngine
    from robotgammon.play.players import EnginePlayer, RandomDice

    g = Game(match=MatchState(length=5, score=[2, 3]))
    dice = RandomDice(seed=4)
    g.opening_roll(*dice.roll()) or g.opening_roll(5, 3)
    player = EnginePlayer(HeuristicEngine())
    for _ in range(9):
        g.play(player.choose_play(g))
        g.roll(*dice.roll())
    g.cube.value, g.cube.owner = 2, Color.BLACK
    d = json.loads(json.dumps(game_to_dict(g, phase="human_move")))
    back = game_from_dict(d)
    assert (back.white, back.black, back.turn, back.dice) == (g.white, g.black, g.turn, g.dice)
    assert (back.cube.value, back.cube.owner, back.match.score, back.match.length) == (2, Color.BLACK, [2, 3], 5)
    assert [p.submoves for p in back.legal_plays()] == [p.submoves for p in g.legal_plays()]
    assert d["phase"] == "human_move" and d["moves"] == 9
