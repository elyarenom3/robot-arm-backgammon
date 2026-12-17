"""How well do the eyes work? The perception numbers I care about, measured on
rendered tables where I know the truth.

For each scene I take a random position, roll, play a random legal move, lay the
result out on the simulated table with sloppy human placement, and render it from one
of several camera poses with random lighting. Then:

  per-point accuracy   share of points where the detector counted exactly the visible
                       checkers (stacks taller than a row hide some, and that's fine)
  raw exact match      every region of the board counted right, straight from the detector
  exact after 15+15    the most likely full position given only that each side has 15
                       checkers (what I do at setup, with no history)
  exact after rules    the most likely legal result of the move just played (what I do
                       during a game). This is the number that matters.
  accepted right/wrong the same, but only where one frame is sure enough for the game
                       to accept it without looking again or asking (confidence 0.97, and
                       the move explains the whole picture).
                       In a game a wrong move gets through only as "accepted wrong".

The dice get the same treatment: two dice rolled into the tray, sometimes one of them
cocked against the wall, read by the small CNN the rig uses (or the classical reader).

    python scripts/bench_perception.py --scenes 200 [--classical] [--out bench/perception.json]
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
from robotgammon.manager.fsm import ManagerConfig
from robotgammon.perception.board_state import visible_counts
from robotgammon.perception.pipeline import Perception
from robotgammon.perception.render import Renderer, RenderStyle, default_camera
from robotgammon.sim.rig import build_sim_rig


def board_scenes(rig, n: int, seed: int, sloppiness: float, cams: int, use_cnn: bool,
                 cfg: ManagerConfig | None = None) -> dict:
    cfg = cfg or ManagerConfig()
    w, geom = rig.world, rig.geom
    rng = np.random.default_rng(seed)
    pyrng = random.Random(seed)
    setups = {}
    points_right = points_total = 0
    raw = resync = rules = 0
    sure_right = sure_wrong = 0  # what one frame would let the game accept on its own
    scenes = 0
    misses = []
    for pos in random_positions(n, seed=seed + 7):
        dice = (pyrng.randint(1, 6), pyrng.randint(1, 6))
        plays = legal_plays(pos, *dice)
        play = pyrng.choice(plays)
        mover = Color.WHITE if pyrng.random() < 0.5 else Color.BLACK
        # pos is from the mover's side: me = mover.
        if mover is Color.WHITE:
            before, after = (pos.me, pos.opp), (play.result.me, play.result.opp)
        else:
            before, after = (pos.opp, pos.me), (play.result.opp, play.result.me)
        k = int(rng.integers(0, cams))
        if k not in setups:
            r = Renderer(geom, default_camera(seed=k))
            setups[k] = (r, Perception(geom, r.cam, use_cnn=use_cnn))
        r, per = setups[k]
        w.set_position(after[0], after[1], sloppiness=sloppiness)
        img = r.render(w.snapshot(), RenderStyle.randomize(rng), rng)
        obs = per.board(img).observation
        vis = visible_counts(after[0], after[1], geom)
        all_right = True
        for key, v in vis.items():
            ok = obs.counts.get(key, (0, 0)) == v
            all_right &= ok
            if key[0] == "point":
                points_total += 1
                points_right += ok
        raw += all_right
        rw, rb, _ = per.estimator.resync(obs)
        resync += (tuple(rw), tuple(rb)) == (tuple(after[0]), tuple(after[1]))
        est = per.estimator.after_roll(before[0], before[1], mover, dice, obs)
        hit = (est.best.white, est.best.black) == (tuple(after[0]), tuple(after[1]))
        rules += hit
        sure = est.confidence >= cfg.accept_confidence and per.estimator.explains(est.best, obs, cfg.fit_margin)
        if sure:
            sure_right += hit
            sure_wrong += not hit
        if not hit:
            misses.append({"scene": scenes, "camera": k, "dice": list(dice), "mover": mover.name.lower(),
                           "confidence": round(est.confidence, 4), "sure": bool(sure), "before": [list(before[0]), list(before[1])],
                           "really": [list(after[0]), list(after[1])],
                           "read": [list(est.best.white), list(est.best.black)], "label": est.best.label,
                           "seen": {f"{key[0]} {key[1]}": [list(v), list(vis[key])]
                                    for key, v in obs.counts.items() if tuple(v) != tuple(vis[key])}})
        scenes += 1
    return {"scenes": scenes, "per_point_accuracy": points_right / max(1, points_total),
            "raw_exact": raw / max(1, scenes), "exact_after_15_15": resync / max(1, scenes),
            "exact_after_rules": rules / max(1, scenes), "misses_after_rules": misses,
            "accept_confidence": cfg.accept_confidence, "accepted_right": sure_right / max(1, scenes),
            "accepted_wrong": sure_wrong / max(1, scenes)}


def dice_scenes(rig, n: int, seed: int, cams: int, use_cnn: bool, p_cocked: float) -> dict:
    from robotgammon.core.position import INITIAL_SIDE

    w, geom = rig.world, rig.geom
    rng = np.random.default_rng(seed + 1)
    w.set_position(INITIAL_SIDE, INITIAL_SIDE)
    w.set_dice([1, 1])
    w.p_cocked = p_cocked  # the world tilts a cocked die against the tray wall
    setups = {}
    flat = right = wrong = unread = 0
    cocked = caught = 0
    false_cocked = 0
    for _ in range(n):
        k = int(rng.integers(0, cams))
        if k not in setups:
            r = Renderer(geom, default_camera(seed=k))
            setups[k] = (r, Perception(geom, r.cam, use_cnn=use_cnn))
        r, per = setups[k]
        w.human_roll()
        any_c = any(d.cocked for d in w.dice)
        img = r.render(w.snapshot(), RenderStyle.randomize(rng), rng)
        reading = per.dice(img)
        if any_c:
            cocked += 1
            caught += reading.any_cocked
            continue
        flat += 1
        truth = [d.value for d in sorted(w.dice, key=lambda d: d.pos[0])]
        if reading.any_cocked:
            false_cocked += 1
        elif reading.ok:
            right += reading.values == truth
            wrong += reading.values != truth
        else:
            unread += 1
    return {"throws": n, "flat": flat, "read_right": right / max(1, flat), "read_wrong": wrong / max(1, flat),
            "unreadable": unread / max(1, flat), "flat_called_cocked": false_cocked / max(1, flat),
            "cocked": cocked, "cocked_caught": caught / max(1, cocked)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--dice", type=int, default=200, help="dice throws to read")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sloppiness", type=float, default=2.5, help="mm, how carelessly checkers are put down")
    ap.add_argument("--cameras", type=int, default=6, help="different camera poses to render from")
    ap.add_argument("--p-cocked", type=float, default=0.1, help="chance each die lands cocked")
    ap.add_argument("--classical", action="store_true", help="read dice with the classical reader, not the CNN")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rig = build_sim_rig(seed=args.seed, calibrate_arm=False)
    rig.ctl.park()
    cnn = not args.classical
    board = board_scenes(rig, args.scenes, args.seed, args.sloppiness, args.cameras, cnn)
    dice = dice_scenes(rig, args.dice, args.seed, args.cameras, cnn, args.p_cocked)
    print(f"Board, {board['scenes']} scenes, {args.cameras} camera poses, {args.sloppiness} mm sloppiness")
    print("| | |\n|---|---|")
    print(f"| per-point count accuracy | {100 * board['per_point_accuracy']:.2f}% |")
    print(f"| exact board, raw detections | {100 * board['raw_exact']:.1f}% |")
    print(f"| exact board, 15+15 filter | {100 * board['exact_after_15_15']:.1f}% |")
    print(f"| exact board, legal-move filter | {100 * board['exact_after_rules']:.1f}% |")
    print(f"| one frame sure enough to accept (>= {board['accept_confidence']}), and right | "
          f"{100 * board['accepted_right']:.1f}% |")
    wrong = round(board["accepted_wrong"] * board["scenes"])
    print(f"| one frame sure enough to accept, and wrong | {wrong} of {board['scenes']} "
          f"({100 * board['accepted_wrong']:.2f}%) |")
    if not dice["throws"]:
        _save(args.out, args, board, dice)
        return
    print()
    print(f"Dice ({'CNN' if cnn else 'classical reader'}), {dice['throws']} throws, {dice['cocked']} with a cocked die")
    print("| | |\n|---|---|")
    print(f"| flat dice read right | {100 * dice['read_right']:.1f}% |")
    print(f"| flat dice read wrong | {100 * dice['read_wrong']:.1f}% |")
    print(f"| flat dice not readable (look again) | {100 * dice['unreadable']:.1f}% |")
    print(f"| flat dice called cocked (needless reroll) | {100 * dice['flat_called_cocked']:.1f}% |")
    print(f"| cocked dice caught | {100 * dice['cocked_caught']:.1f}% |")
    _save(args.out, args, board, dice)


def _save(path, args, board: dict, dice: dict) -> None:
    if path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"args": vars(args), "board": board, "dice": dice}, indent=1))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
