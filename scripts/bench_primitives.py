"""How well do the hands work? Pick-and-place on many random moves, on the simulated table.

For each move I lay out a random position (sampled from random games, so hits, the bar
and bear-offs all turn up) with the human's checkers put down a little crooked, roll,
pick a random legal play for the robot, and let it do the play the way it does in a
game: the camera says where each checker really is (the oracle, with 0.3 mm of
noise), the arm picks it there and puts it where it belongs, and since the cup can't feel
whether it has one, the camera checks that too. Then I check against the simulator's
ground truth:

  move done right   every checker picked up, and the table afterwards reads as the
                    position after the play, with nothing tipped over
  pick first try    the cup sealed on the first go
  over-squashed     picks and places that pushed on past what the bellows can give
  place error       how far each placed checker really is from where I aimed (mm)
  time              per checker, in the simulated arm's own clock (the real arm's speed)

    python scripts/bench_primitives.py --moves 1000 [--out bench/primitives.json]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from robotgammon.core.moves import legal_plays
from robotgammon.core.position import Color
from robotgammon.core.sampling import random_positions
from robotgammon.manip.confirm import PickConfirmer
from robotgammon.manip.executor import Executor
from robotgammon.manip.planner import plan_play
from robotgammon.manip.primitives import ManipulationError
from robotgammon.sim.rig import build_sim_rig
from robotgammon.sim.session import OraclePerception


def _spread(v: list[float]) -> dict:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sloppiness", type=float, default=1.5, help="mm, how carelessly the human's checkers sit")
    ap.add_argument("--misses", type=float, default=0.0,
                    help="share of grips that fail for no good reason (dust, a scratched checker)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rig = build_sim_rig(seed=args.seed, p_miss=args.misses, fast=False)
    geom, world = rig.geom, rig.world
    me = geom.robot_color
    per = OraclePerception(world, geom, seed=args.seed)
    rng = random.Random(args.seed)
    world.hands = []
    world.squashed.clear()
    confirm = PickConfirmer(geom, per.board, rig.manip.park, per.hidden)
    moves = done_right = transfers = first_try = picked = 0
    errors: list[float] = []
    seconds: list[float] = []
    failures: list[dict] = []
    for pos in random_positions(args.moves * 3, seed=args.seed + 1):
        if moves >= args.moves:
            break
        dice = (rng.randint(1, 6), rng.randint(1, 6))
        plays = [p for p in legal_plays(pos, *dice) if p.submoves]
        if not plays:
            continue
        play = rng.choice(plays)
        # pos is from the mover's side, and the mover is the robot.
        white, black = (pos.me, pos.opp) if me is Color.WHITE else (pos.opp, pos.me)
        after = (play.result.me, play.result.opp) if me is Color.WHITE else (play.result.opp, play.result.me)
        world.set_position(white, black, sloppiness=args.sloppiness)
        rig.ctl.park()
        plan = plan_play(white, black, me, play, geom)
        ex = Executor(rig.manip, lambda slot, color: per.locate(slot, color), verify_every=False,
                      clock=lambda: rig.arm.clock, confirm=confirm)
        moves += 1
        try:
            ex.run(plan)
            ok = True
        except ManipulationError as e:
            ok = False
            failures.append({"move": moves, "dice": list(dice), "error": str(e)})
        for r in ex.results:
            transfers += 1
            first_try += r.attempts == 1 and r.target_xy is not None
            picked += r.target_xy is not None
            seconds.append(r.seconds)
            if r.target_xy is not None:
                near = [c for c in world.checkers if c.color is r.transfer.color and c is not world.held]
                d = min(float(np.linalg.norm(c.pos[:2] - r.target_xy)) for c in near)
                errors.append(d)
        w, b, problems = world.counts()
        right = ok and (tuple(w), tuple(b)) == (tuple(after[0]), tuple(after[1])) and not problems["tilted"]
        done_right += right
        if ok and not right:
            failures.append({"move": moves, "dice": list(dice), "error": "table doesn't match the play",
                             "tilted": len(problems["tilted"]), "outside": len(problems["outside"])})
        if moves % 100 == 0:
            print(f"{moves} moves, {done_right} right, {transfers} checkers", flush=True)

    err = _spread(errors)
    sec = _spread(seconds)
    over4 = sum(1 for e in errors if e > 4.0)
    print()
    print(f"Pick and place, {moves} random moves ({transfers} checkers), simulated table")
    print("| | |\n|---|---|")
    print(f"| moves done right | {done_right}/{moves} ({100 * done_right / max(1, moves):.1f}%) |")
    print(f"| checkers picked up first try | {first_try}/{transfers} ({100 * first_try / max(1, transfers):.1f}%) |")
    print(f"| checkers picked up at all | {picked}/{transfers} |")
    if err["n"]:
        print(f"| placement error | mean {err['mean']:.2f} mm, p95 {err['p95']:.2f} mm, max {err['max']:.2f} mm |")
        print(f"| placed more than 4 mm off | {over4} |")
    if sec["n"]:
        print(f"| time per checker (real arm speed) | mean {sec['mean']:.1f} s, p95 {sec['p95']:.1f} s |")
    hard = [x for x in world.squashed if x > 1.0]
    print(f"| over-squashed by more than 1 mm | {len(hard)}{f', worst {max(hard):.1f} mm' if hard else ''} |")
    print(f"| had to park to see whether a checker came along | {confirm.stats['parked']} of {confirm.stats['asked']} |")
    print(f"| empty picks caught by the camera | {confirm.stats['missed']} |")
    if failures:
        print(f"\nfirst failures: {failures[:5]}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"args": vars(args), "moves": moves, "done_right": done_right,
                                   "transfers": transfers, "first_try": first_try, "picked": picked,
                                   "place_error_mm": err, "over_4mm": over4, "seconds": sec,
                                   "over_squashed_mm": world.squashed, "confirm": confirm.stats,
                                   "failures": failures}, indent=1))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
