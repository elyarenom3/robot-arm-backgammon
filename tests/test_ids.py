import random

import pytest
from conftest import needs_gnubg

from robotgammon.core import Position
from robotgammon.core.ids import (
    MatchIdFields,
    match_id,
    parse_match_id,
    position_from_id,
    position_id,
)
from robotgammon.core.sampling import random_positions


def test_initial_position_id():
    assert position_id(Position.initial()) == "4HPwATDgc/ABMA"
    assert position_from_id("4HPwATDgc/ABMA") == Position.initial()


def test_position_id_roundtrip():
    for pos in random_positions(300, seed=5):
        assert position_from_id(position_id(pos)) == pos


def test_match_id_roundtrip():
    rng = random.Random(0)
    for _ in range(200):
        f = MatchIdFields(
            cube=1 << rng.randint(0, 6),
            cube_owner=rng.choice([-1, 0, 1]),
            player_on_roll=rng.randint(0, 1),
            crawford=rng.random() < 0.3,
            game_state=rng.randint(0, 4),
            turn=rng.randint(0, 1),
            doubled=rng.random() < 0.2,
            resigned=rng.randint(0, 3),
            dice=(rng.randint(0, 6), rng.randint(0, 6)),
            match_length=rng.randint(0, 25),
            score=(rng.randint(0, 24), rng.randint(0, 24)),
        )
        f = MatchIdFields(**{**f.__dict__, "jacoby": f.match_length == 0 and rng.random() < 0.5})
        assert parse_match_id(match_id(f)) == f


@needs_gnubg
@pytest.mark.gnubg
def test_position_id_matches_gnubg(gnubg_module):
    g = gnubg_module
    for pos in random_positions(300, seed=17):
        board = (tuple(pos.opp), tuple(pos.me))
        assert position_id(pos) == g.positionid(board)
        assert g.positionfromid(position_id(pos)) == board


@needs_gnubg
@pytest.mark.gnubg
def test_match_id_matches_gnubg(gnubg_module):
    g = gnubg_module
    rng = random.Random(3)
    for _ in range(100):
        length = rng.choice([0, 1, 3, 5, 7, 11])
        score = (rng.randint(0, max(0, length - 1)), rng.randint(0, max(0, length - 1)))
        cube = 1 << rng.randint(0, 4)
        owner = rng.choice([-1, 0, 1])
        move = rng.randint(0, 1)
        crawford = int(length > 0 and rng.random() < 0.3)
        # gnubg.posinfo stores the larger die first, so I compare in that order.
        dice = tuple(sorted((rng.randint(1, 6), rng.randint(1, 6)), reverse=True))
        ci = g.cubeinfo(cube, owner, move, length, score, crawford)
        pi = g.posinfo(move, 0, 0, 1, dice)
        ours = match_id(
            MatchIdFields(
                cube=cube,
                cube_owner=owner,
                player_on_roll=move,
                crawford=bool(crawford),
                turn=move,
                dice=dice,
                match_length=length,
                score=score,
                jacoby=bool(ci["jacoby"]),
            )
        )
        assert ours == g.matchid(ci, pi)
