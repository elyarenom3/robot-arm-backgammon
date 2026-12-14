"""Random positions for tests, benchmarks and synthetic data.

Uniformly random checker placements are mostly unrealistic (nobody has 9 checkers on
their 20-point), so I generate positions by playing random legal moves from the start.
That covers bar entries, hits, races and bear-offs in roughly the mix real games have.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from .moves import legal_plays
from .position import Position


def random_roll(rng: random.Random) -> tuple[int, int]:
    return rng.randint(1, 6), rng.randint(1, 6)


def random_walk(rng: random.Random, max_turns: int = 200) -> Iterator[Position]:
    """Yield every position (player on roll's view) of one random game."""
    pos = Position.initial()
    for _ in range(max_turns):
        yield pos
        d1, d2 = random_roll(rng)
        play = rng.choice(legal_plays(pos, d1, d2))
        nxt = play.result
        if nxt.my_off == 15:
            return
        pos = nxt.swap()


def random_positions(n: int, seed: int = 0, keep_prob: float = 0.3) -> list[Position]:
    """n positions sampled from random games (each kept with probability keep_prob)."""
    rng = random.Random(seed)
    out: list[Position] = []
    while len(out) < n:
        for pos in random_walk(rng):
            if rng.random() < keep_prob:
                out.append(pos)
                if len(out) >= n:
                    break
    return out
