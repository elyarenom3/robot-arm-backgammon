"""A numba move generator for self-play training.

Exact Bellman backups need every afterstate of every one of the 21 rolls for every
training position, which is far too slow through robotgammon.core.moves. This module
implements the same rules over int8 arrays (row = my 25 slots then the opponent's 25)
and is cross-checked against the reference generator in the tests.

Without numba installed the functions still work (plain Python on numpy arrays, slow),
so nothing breaks on a machine without it; training just takes longer.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


ROW = 50  # me[0..24] then opp[0..24]
LEVEL_CAP = 8192
ROLLS = np.array([(d1, d2) for d1 in range(1, 7) for d2 in range(d1, 7)], dtype=np.int64)
ROLL_WEIGHTS = np.array([1.0 if a == b else 2.0 for a, b in ROLLS], dtype=np.float64) / 36.0


@njit(cache=True)
def _hash(row):
    h = np.uint64(1469598103934665603)
    for k in range(ROW):
        h = (h ^ np.uint64(row[k] + 3)) * np.uint64(1099511628211)
    return h


@njit(cache=True)
def _single(row, die, src, dst, hit):
    """Single-checker moves for one die. Returns how many were written."""
    if row[24] > 0:
        d = 24 - die
        o = row[25 + 23 - d]
        if o < 2:
            src[0] = 24
            dst[0] = d
            hit[0] = 1 if o == 1 else 0
            return 1
        return 0
    highest = -1
    for i in range(23, -1, -1):
        if row[i] > 0:
            highest = i
            break
    can_off = highest < 6
    n = 0
    for i in range(highest, -1, -1):
        if row[i] == 0:
            continue
        d = i - die
        if d >= 0:
            o = row[25 + 23 - d]
            if o < 2:
                src[n] = i
                dst[n] = d
                hit[n] = 1 if o == 1 else 0
                n += 1
        elif can_off and (d == -1 or i == highest):
            src[n] = i
            dst[n] = -1
            hit[n] = 0
            n += 1
    return n


@njit(cache=True)
def _expand(frontier, nf, die, out, out_hash):
    """Apply one die to every state in the frontier; dedupe results. Returns count."""
    src = np.empty(16, np.int64)
    dst = np.empty(16, np.int64)
    hit = np.empty(16, np.int64)
    n = 0
    for f in range(nf):
        row = frontier[f]
        k = _single(row, die, src, dst, hit)
        for j in range(k):
            new = row.copy()
            new[src[j]] -= 1
            if dst[j] >= 0:
                new[dst[j]] += 1
                if hit[j] == 1:
                    new[25 + 23 - dst[j]] -= 1
                    new[25 + 24] += 1
            h = _hash(new)
            dup = False
            for q in range(n):
                if out_hash[q] == h:
                    same = True
                    for c in range(ROW):
                        if out[q, c] != new[c]:
                            same = False
                            break
                    if same:
                        dup = True
                        break
            if not dup:
                if n >= out.shape[0]:
                    raise ValueError("afterstate buffer too small")
                out[n] = new
                out_hash[n] = h
                n += 1
    return n


@njit(cache=True)
def _run_order(start, order, norder, buf_a, buf_b, hash_a, hash_b):
    """Breadth-first over one dice order. Returns (depth, count, which_buffer)."""
    buf_a[0] = start
    nf = 1
    depth = 0
    cur_is_a = True
    for t in range(norder):
        if cur_is_a:
            n = _expand(buf_a, nf, order[t], buf_b, hash_b)
        else:
            n = _expand(buf_b, nf, order[t], buf_a, hash_a)
        if n == 0:
            break
        nf = n
        depth += 1
        cur_is_a = not cur_is_a
    return depth, nf, cur_is_a


@njit(cache=True)
def afterstates_row(start, d1, d2, out):
    """All distinct legal results for one roll, written to `out`. Returns the count.

    With no legal move the single result is the unchanged position."""
    a1 = np.empty((LEVEL_CAP, ROW), np.int8)
    b1 = np.empty((LEVEL_CAP, ROW), np.int8)
    ha = np.empty(LEVEL_CAP, np.uint64)
    hb = np.empty(LEVEL_CAP, np.uint64)
    order = np.empty(4, np.int64)
    if d1 == d2:
        for t in range(4):
            order[t] = d1
        depth, n, in_a = _run_order(start, order, 4, a1, b1, ha, hb)
        if depth == 0:
            out[0] = start
            return 1
        src = a1 if in_a else b1
        for i in range(n):
            out[i] = src[i]
        return n

    a2 = np.empty((LEVEL_CAP, ROW), np.int8)
    b2 = np.empty((LEVEL_CAP, ROW), np.int8)
    ha2 = np.empty(LEVEL_CAP, np.uint64)
    hb2 = np.empty(LEVEL_CAP, np.uint64)
    order[0] = d1
    order[1] = d2
    dep1, n1, in_a1 = _run_order(start, order, 2, a1, b1, ha, hb)
    order[0] = d2
    order[1] = d1
    dep2, n2, in_a2 = _run_order(start, order, 2, a2, b2, ha2, hb2)
    best = max(dep1, dep2)
    if best == 0:
        out[0] = start
        return 1
    r1 = a1 if in_a1 else b1
    r2 = a2 if in_a2 else b2
    h1 = ha if in_a1 else hb
    h2 = ha2 if in_a2 else hb2
    use1 = dep1 == best
    use2 = dep2 == best
    if best == 1:
        # Only one die can be played: it must be the larger one if that is possible.
        big_first_1 = d1 > d2
        if big_first_1 and use1:
            use2 = False
        elif (not big_first_1) and use2:
            use1 = False
    n = 0
    if use1:
        for i in range(n1):
            out[n] = r1[i]
            n += 1
    if use2:
        for i in range(n2):
            h = h2[i]
            dup = False
            if use1:
                for q in range(n1):
                    if h1[q] == h:
                        same = True
                        for c in range(ROW):
                            if r1[q, c] != r2[i, c]:
                                same = False
                                break
                        if same:
                            dup = True
                            break
            if not dup:
                out[n] = r2[i]
                n += 1
    return n


@njit(cache=True)
def all_rolls_row(start, out, roll_idx):
    """Afterstates of all 21 rolls. Returns the total count; roll_idx[k] is the roll of out[k]."""
    tmp = np.empty((LEVEL_CAP, ROW), np.int8)
    total = 0
    for r in range(21):
        n = afterstates_row(start, ROLLS[r, 0], ROLLS[r, 1], tmp)
        if total + n > out.shape[0]:
            raise ValueError("output buffer too small")
        for i in range(n):
            out[total + i] = tmp[i]
            roll_idx[total + i] = r
        total += n
    return total


@njit(cache=True)
def batch_all_rolls(starts, out, roll_idx, owner):
    """Afterstates of all rolls for a batch of positions, concatenated.

    owner[k] says which input row produced out[k]. Returns the total count."""
    tmp = np.empty((LEVEL_CAP * 4, ROW), np.int8)
    tmp_r = np.empty(LEVEL_CAP * 4, np.int64)
    total = 0
    for b in range(starts.shape[0]):
        n = all_rolls_row(starts[b], tmp, tmp_r)
        if total + n > out.shape[0]:
            raise ValueError("output buffer too small")
        for i in range(n):
            out[total + i] = tmp[i]
            roll_idx[total + i] = tmp_r[i]
            owner[total + i] = b
        total += n
    return total


# ---------------------------------------------------------------------- python helpers
def to_row(me, opp) -> np.ndarray:
    row = np.zeros(ROW, np.int8)
    row[:25] = me
    row[25:] = opp
    return row


def afterstates(me, opp, d1: int, d2: int) -> np.ndarray:
    out = np.empty((LEVEL_CAP, ROW), np.int8)
    n = afterstates_row(to_row(me, opp), d1, d2, out)
    return out[:n].copy()


def swap_rows(rows: np.ndarray) -> np.ndarray:
    """Switch perspective: the opponent becomes the player on roll."""
    return np.concatenate([rows[:, 25:], rows[:, :25]], axis=1)


@njit(cache=True)
def batch_one_roll(starts, dice, out, owner):
    """Afterstates of one given roll per position (dice[b] = (d1, d2)). Returns the count."""
    tmp = np.empty((LEVEL_CAP, ROW), np.int8)
    total = 0
    for b in range(starts.shape[0]):
        n = afterstates_row(starts[b], dice[b, 0], dice[b, 1], tmp)
        if total + n > out.shape[0]:
            raise ValueError("output buffer too small")
        for i in range(n):
            out[total + i] = tmp[i]
            owner[total + i] = b
        total += n
    return total


def outcome_of(rows: np.ndarray) -> np.ndarray:
    """For afterstates where the mover just bore off everything: points 1, 2 or 3.
    0 for positions that are not finished."""
    me_left = rows[:, :25].sum(axis=1)
    opp = rows[:, 25:].astype(np.int64)
    opp_off = 15 - opp.sum(axis=1)
    bg = (opp[:, 24] > 0) | (opp[:, 18:24].sum(axis=1) > 0)
    pts = np.where(opp_off > 0, 1, np.where(bg, 3, 2))
    return np.where(me_left == 0, pts, 0)
