"""Cross-check my legal move generator against gnubg (or wildbg) on many random positions.

    python scripts/crosscheck_movegen.py --n 100000
    python scripts/crosscheck_movegen.py --n 100000 --against wildbg   # wildbg running on :8082

I sample positions from random games (so bar entries, hits and bear-offs all show up),
roll random dice, and compare the set of resulting positions with what gnubg lists.
"""

from __future__ import annotations

import argparse
import random
import sys
import time

from robotgammon.core.moves import legal_plays
from robotgammon.core.notation import apply_segments
from robotgammon.core.sampling import random_positions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--against", choices=["gnubg", "wildbg"], default="gnubg")
    ap.add_argument("--url", default="http://localhost:8082", help="where wildbg is")
    args = ap.parse_args()
    theirs_of = _gnubg_plays() if args.against == "gnubg" else _wildbg_plays(args.url)
    rng = random.Random(args.seed)
    t0 = time.time()
    mismatches = 0
    positions = random_positions(args.n, seed=args.seed)
    for k, pos in enumerate(positions, start=1):
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        ours = {p.result for p in legal_plays(pos, d1, d2) if p.submoves}
        theirs = theirs_of(pos, d1, d2)
        if ours != theirs:
            mismatches += 1
            print(f"MISMATCH {pos.me} {pos.opp} {d1}-{d2}: mine {len(ours)} {args.against} {len(theirs)}")
        if k % 10_000 == 0:
            print(f"{k} positions, {mismatches} mismatches, {time.time() - t0:.0f}s")
    print(f"done: {args.n} positions against {args.against}, {mismatches} mismatches")
    return 1 if mismatches else 0


def _gnubg_plays():
    import gnubg

    gnubg.command("set display off")
    gnubg.command("new session")
    ci = gnubg.cubeinfo(1, -1, 1, 0, (0, 0), 0)
    ec = gnubg.evalcontext(0, 0, 1, 0, 0.0)

    def plays(pos, d1, d2) -> set:
        out = set()
        for m in gnubg.findbestmoves((tuple(pos.opp), tuple(pos.me)), ci, ec, (d1, d2)):
            mv = m["move"]
            out.add(apply_segments(pos, [(mv[i], mv[i + 1], False) for i in range(0, len(mv), 2)]))
        return out

    return plays


def _wildbg_plays(url: str):
    from robotgammon.engine.wildbg import WildbgEngine, position_params

    eng = WildbgEngine(url)

    def plays(pos, d1, d2) -> set:
        # wildbg's /move lists every legal play, not just its favourites.
        data = eng._get("/move", {"die1": d1, "die2": d2, **position_params(pos)})
        return {apply_segments(pos, [(s["from"], s["to"], False) for s in m["play"]])
                for m in data["moves"] if m["play"]}

    return plays


if __name__ == "__main__":
    sys.exit(main())
