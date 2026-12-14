"""The engine table: how strong and how fast is each brain I could put in the robot?

For every engine:
  decisions/s   checker decisions ranked per second on random positions (one thread)
  PR            approximate PR of its checker play, scored by a stronger reference
                (gnubg 2-ply by default) over games against the baseline. Cube
                decisions aren't in it. An engine scored by itself gets 0, which says
                nothing, so that cell is left out.
  ppg vs base   points per game against the baseline, paired dice, money games with a
                95% bootstrap interval over the pairs. Cubeless unless --cubeful: the
                heuristic player and my net have naive cube handling, and one bad take
                at 8 swamps everything the checker play says.

    python scripts/bench_engines.py --engines gnubg:3,gnubg:2,gnubg:0,net:runs/td/sampled_256/best.pt,heuristic \\
        --baseline gnubg:0 --games 400 --pr-games 20 --out bench/engines.json

wildbg joins in if it is running (`--engines ...,wildbg`); see engine/wildbg.py.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from robotgammon.core.match import MatchState
from robotgammon.core.moves import legal_plays
from robotgammon.core.position import Color
from robotgammon.core.sampling import random_positions
from robotgammon.engine import make_engine
from robotgammon.eval.duel import duel
from robotgammon.eval.error_rate import ErrorReport, score_game
from robotgammon.eval.stats import bootstrap_ci
from robotgammon.play.players import EnginePlayer, RandomDice
from robotgammon.play.runner import play_game


def speed(engine, n: int, seed: int) -> float:
    rng = random.Random(seed)
    jobs = []
    for p in random_positions(n * 2, seed=seed):
        d = (rng.randint(1, 6), rng.randint(1, 6))
        if len(legal_plays(p, *d)) > 1:
            jobs.append((p, d))
        if len(jobs) == n:
            break
    t = time.perf_counter()
    for p, d in jobs:
        engine.rank_plays(p, d)
    return len(jobs) / (time.perf_counter() - t)


def pr(engine, baseline, reference, games: int, seed: int) -> ErrorReport:
    """Play `games` cubeless money games against the baseline, half on each side, and
    score the engine's own checker decisions."""
    rep = ErrorReport()
    me, base = EnginePlayer(engine, use_cube=False), EnginePlayer(baseline, use_cube=False)
    for i in range(games):
        color = Color.WHITE if i % 2 == 0 else Color.BLACK
        white, black = (me, base) if color is Color.WHITE else (base, me)
        g = play_game(MatchState(length=0, jacoby=False, use_cube=False), white, black, RandomDice(seed + i))
        rep.decisions += score_game(g, reference, color=color).decisions
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="gnubg:2,gnubg:0,heuristic")
    ap.add_argument("--baseline", default="gnubg:0")
    ap.add_argument("--reference", default="gnubg:2")
    ap.add_argument("--games", type=int, default=200, help="duel games against the baseline (paired)")
    ap.add_argument("--pr-games", type=int, default=10)
    ap.add_argument("--speed-positions", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cubeful", action="store_true", help="play the duel with the cube")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    baseline = make_engine(args.baseline)
    reference = make_engine(args.reference)
    rows = []
    for spec in [s.strip() for s in args.engines.split(",") if s.strip()]:
        try:
            eng = make_engine(spec)
            dps = speed(eng, args.speed_positions, args.seed)
        except Exception as e:
            print(f"{spec}: unavailable ({e})")
            continue
        row = {"engine": spec, "decisions_per_s": dps}
        t0 = time.time()
        if spec != args.reference and args.pr_games:
            rep = pr(eng, baseline, reference, args.pr_games, args.seed)
            row.update(pr=rep.approx_pr, memg=rep.error_rate_memg, decisions=rep.unforced)
        if spec != args.baseline and args.games:
            res = duel(eng, baseline, games=args.games, seed=args.seed, use_cube=args.cubeful)
            mean, lo, hi = bootstrap_ci([s / 2 for s in res.pair_scores])
            row.update(ppg=mean, ppg_lo=lo, ppg_hi=hi, games=res.games)
        row["seconds"] = time.time() - t0
        rows.append(row)
        print(json.dumps(row), flush=True)
    print()
    print(f"Reference for PR: {args.reference}. Baseline: {args.baseline}, "
          f"{'cubeful' if args.cubeful else 'cubeless'} money games.")
    print("| engine | decisions/s | PR (checker play) | ppg vs baseline (95% CI) | games |")
    print("|---|---|---|---|---|")
    for r in rows:
        if "pr" in r:
            prs = f"{r['pr']:.1f} ({r['decisions']} decisions)"
        else:
            prs = "reference" if r["engine"] == args.reference else "-"
        if "ppg" in r:
            ppg = f"{r['ppg']:+.3f} ({r['ppg_lo']:+.3f} to {r['ppg_hi']:+.3f})"
        else:
            ppg = "baseline" if r["engine"] == args.baseline else "-"
        print(f"| {r['engine']} | {r['decisions_per_s']:.0f} | {prs} | {ppg} | {r.get('games', '-')} |")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
