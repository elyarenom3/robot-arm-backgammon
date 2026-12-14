import random

import numpy as np
from conftest import needs_numba

from robotgammon.core import Position, legal_plays
from robotgammon.core.sampling import random_positions
from robotgammon.td.fastmoves import (
    ROLL_WEIGHTS,
    ROLLS,
    afterstates,
    batch_all_rolls,
    swap_rows,
    to_row,
)


def as_set(rows):
    return {tuple(int(x) for x in r) for r in rows}


def reference(pos, d1, d2):
    return {tuple(p.result.me) + tuple(p.result.opp) for p in legal_plays(pos, d1, d2)}


def test_rolls_table():
    assert len(ROLLS) == 21
    assert abs(ROLL_WEIGHTS.sum() - 1.0) < 1e-12


@needs_numba
def test_fast_generator_matches_reference():
    rng = random.Random(0)
    for pos in random_positions(500, seed=31):
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        assert as_set(afterstates(pos.me, pos.opp, d1, d2)) == reference(pos, d1, d2), (pos.me, pos.opp, d1, d2)


@needs_numba
def test_special_cases_match_reference():
    cases = [
        (Position.from_points({25: 1, 6: 14}, {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3}), 6, 6),
        (Position.from_points({24: 1}, {12: 2, 2: 13}), 6, 5),
        (Position.from_points({24: 1}, {7: 2, 12: 2, 2: 11}), 6, 5),
        (Position.from_points({5: 1, 2: 1}, {1: 15}), 6, 1),
        (Position.from_points({25: 2, 6: 13}, {1: 15}), 3, 3),
    ]
    for pos, d1, d2 in cases:
        assert as_set(afterstates(pos.me, pos.opp, d1, d2)) == reference(pos, d1, d2)


@needs_numba
def test_batch_all_rolls_covers_every_roll():
    positions = random_positions(20, seed=4)
    starts = np.stack([to_row(p.me, p.opp) for p in positions])
    out = np.empty((200_000, 50), np.int8)
    ridx = np.empty(200_000, np.int64)
    owner = np.empty(200_000, np.int64)
    n = batch_all_rolls(starts, out, ridx, owner)
    for b, pos in enumerate(positions):
        for r, (d1, d2) in enumerate(ROLLS):
            rows = out[:n][(owner[:n] == b) & (ridx[:n] == r)]
            assert as_set(rows) == reference(pos, int(d1), int(d2))


def test_swap_rows_roundtrip():
    rows = np.stack([to_row(p.me, p.opp) for p in random_positions(10, seed=1)])
    assert np.array_equal(swap_rows(swap_rows(rows)), rows)
