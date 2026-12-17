import random

import pytest
from conftest import needs_gnubg

from robotgammon.core import Position, legal_plays
from robotgammon.core.moves import ALL_ROLLS
from robotgammon.core.notation import IllegalMoveError, format_play, parse_play
from robotgammon.core.position import GameResult
from robotgammon.core.sampling import random_positions


def results(pos, d1, d2):
    return {str(p) for p in legal_plays(pos, d1, d2)}


def test_initial_position_basics():
    pos = Position.initial()
    assert pos.pips() == (167, 167)
    assert pos.my_off == 0 and pos.opp_off == 0
    assert not pos.is_race()
    assert pos.swap() == pos


def test_rolls_cover_36():
    assert len(ALL_ROLLS) == 21
    assert sum(w for _, _, w in ALL_ROLLS) == 36


def test_opening_31_contains_the_point_making_play():
    plays = results(Position.initial(), 3, 1)
    assert "8/5 6/5" in plays
    assert "24/21 6/5" in plays
    assert "13/9" in plays  # one checker using both dice prints as a single hop
    assert len(plays) == 16


def test_bar_must_enter_first():
    pos = Position.from_points({25: 1, 6: 14}, {1: 15})
    assert results(pos, 3, 1) == {"bar/22 6/5", "bar/21"}
    for p in legal_plays(pos, 3, 1):
        assert p.submoves[0].src == 25


def test_closed_board_dances():
    # Opponent holds their points 1..6, which are my 19..24: I cannot enter.
    pos = Position.from_points({25: 1, 6: 14}, {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3})
    plays = legal_plays(pos, 6, 6)
    assert len(plays) == 1 and plays[0].submoves == ()
    assert plays[0].result == pos


def test_hit_sends_checker_to_bar():
    # My checker on 13, opponent blot on their 12 = my 13? use their 15 = my 10.
    pos = Position.from_points({13: 1, 6: 14}, {15: 1, 1: 14})
    play = parse_play(pos, 3, 1, "13/10*/9")
    assert play.result.opp[24] == 1
    assert play.hits == 1


def test_must_use_both_dice_when_possible():
    # A single checker on my 13 with 6-5: playing 13/7 alone is illegal, 13/2 is required.
    pos = Position.from_points({13: 1, 1: 14}, {1: 15})
    plays = legal_plays(pos, 6, 5)
    assert all(len(p.submoves) == 2 for p in plays)


def test_must_play_larger_die_when_only_one_fits():
    # One checker left on my 24 (14 already off). 24/18 and 24/19 are both open, but
    # my 13 (their 12) is blocked, so the dice cannot both be used: the 6 must be played.
    pos = Position.from_points({24: 1}, {12: 2, 2: 13})
    assert results(pos, 6, 5) == {"24/18"}


def test_smaller_die_when_larger_impossible():
    # Same idea but my 18 (their 7) is blocked too, so only the 5 can be played.
    pos = Position.from_points({24: 1}, {7: 2, 12: 2, 2: 11})
    assert results(pos, 6, 5) == {"24/19"}


def test_bear_off_rules():
    pos = Position.from_points({1: 1, 2: 1}, {1: 15})
    assert results(pos, 6, 5) == {"2/off 1/off"}
    pos = Position.from_points({6: 2, 3: 1}, {1: 15})
    texts = results(pos, 6, 1)
    assert texts == {"6/5 6/off", "6/off 3/2"}
    # Not all home: no bearing off.
    pos = Position.from_points({7: 1, 3: 1}, {1: 15})
    assert all("off" not in t or t.startswith("7/") for t in results(pos, 6, 3))


def test_bear_off_with_bigger_die_only_from_highest():
    pos = Position.from_points({4: 1, 2: 1}, {1: 15})
    texts = results(pos, 6, 6)
    assert texts == {"4/off 2/off"}
    pos = Position.from_points({5: 1, 2: 1}, {1: 15})
    assert results(pos, 6, 1) == {"5/off 2/1", "5/off"}


def test_game_result_types():
    pos = Position.from_points({}, {1: 15})
    assert pos.my_off == 15
    assert pos.result_for_winner(True) == GameResult.GAMMON
    pos = Position.from_points({}, {20: 1, 1: 14})  # their 20 = my 5: inside my home board
    assert pos.result_for_winner(True) == GameResult.BACKGAMMON
    pos = Position.from_points({}, {25: 1, 1: 14})
    assert pos.result_for_winner(True) == GameResult.BACKGAMMON
    pos = Position.from_points({}, {1: 14})
    assert pos.result_for_winner(True) == GameResult.SINGLE


def test_race_detection():
    assert Position.from_points({6: 15}, {6: 15}).is_race()
    assert not Position.from_points({24: 1, 6: 14}, {6: 15}).is_race()


def test_signed_roundtrip():
    for pos in random_positions(50, seed=3):
        assert Position.from_signed(pos.to_signed(), pos.me[24], pos.opp[24]) == pos


def test_notation_roundtrip_on_random_positions():
    rng = random.Random(7)
    for pos in random_positions(150, seed=11):
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        for play in legal_plays(pos, d1, d2):
            text = format_play(play.submoves)
            again = parse_play(pos, d1, d2, text)
            assert again.result == play.result, (str(pos), d1, d2, text)


def test_parse_rejects_illegal():
    pos = Position.initial()
    with pytest.raises(IllegalMoveError):
        parse_play(pos, 3, 1, "24/22")
    with pytest.raises(IllegalMoveError):
        parse_play(pos, 6, 6, "24/18(4)")  # 18 is fine but... their 7? use a blocked one
    with pytest.raises(IllegalMoveError):
        parse_play(pos, 5, 5, "6/1")  # my 1 is their 24 with two checkers


def test_parse_accepts_variants():
    pos = Position.initial()
    a = parse_play(pos, 6, 6, "24/18(2) 13/7(2)")
    b = parse_play(pos, 6, 6, "24/18 24/18 13/7 13/7")
    assert a.result == b.result
    c = parse_play(pos, 6, 5, "24/13")
    d = parse_play(pos, 6, 5, "24/18/13")
    assert c.result == d.result


# ----------------------------------------------------------------- gnubg cross-check
def to_gnubg(pos):
    return (tuple(pos.opp), tuple(pos.me))


@needs_gnubg
@pytest.mark.gnubg
def test_move_generator_matches_gnubg(gnubg_module):
    g = gnubg_module
    ci = g.cubeinfo(1, -1, 1, 0, (0, 0), 0)
    ec = g.evalcontext(0, 0, 1, 0, 0.0)
    rng = random.Random(1234)
    checked = 0
    for pos in random_positions(400, seed=99):
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        ours = {p.result for p in legal_plays(pos, d1, d2) if p.submoves}
        theirs = set()
        for m in g.findbestmoves(to_gnubg(pos), ci, ec, (d1, d2)):
            segs = [(m["move"][i], m["move"][i + 1], False) for i in range(0, len(m["move"]), 2)]
            from robotgammon.core.notation import apply_segments

            theirs.add(apply_segments(pos, segs))
        assert ours == theirs, (pos.me, pos.opp, d1, d2)
        checked += 1
    assert checked == 400


@pytest.mark.parametrize("text", ["quit", "hint", "8/x", "13//7", "/", "8", "8/5(", "13/bar", "off/5", "99/1"])
def test_anything_that_isnt_a_move_is_an_illegal_move(text):
    """The terminal asks again after an IllegalMoveError. Anything else ends the match."""
    with pytest.raises(IllegalMoveError):
        parse_play(Position.initial(), 3, 1, text)
