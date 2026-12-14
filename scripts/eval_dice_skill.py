"""Score a dice policy the way the brief asks: N trials, the learned success rate and
the fallback's, separately, with intervals.

A trial is one die, starting somewhere random in the tray, the arm parked or hovering.
Success for the policy means the die went down the tower without the suction fallback.

    python scripts/eval_dice_skill.py --policy scripted --trials 50
    python scripts/eval_dice_skill.py --policy outputs/act/checkpoints/last/pretrained_model --trials 50

Learned policies need LeRobot and see rendered camera images; the scripted one is
told where the die is, so it's a baseline, not a fair fight. On the real arm the same
trials run with `robotgammon rig dice-skill`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from robotgammon.learning import GatedDiceRoller, ScriptedJawPolicy
from robotgammon.learning.skill import summary_text
from robotgammon.sim.rig import build_sim_rig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="scripted", help="'scripted' or a LeRobot pretrained_model folder")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=100, help="different from the demo seed, so trials are unseen")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--size", default="240x320", help="image height x width the policy was trained on")
    ap.add_argument("--out", default=None, help="write every attempt as JSON here")
    args = ap.parse_args()
    rig = build_sim_rig(seed=args.seed)
    world, geom = rig.world, rig.geom
    rng = np.random.default_rng(args.seed)
    frames = None
    if args.policy == "scripted":
        policy = ScriptedJawPolicy(geom, die_size=world.die_size, seed=args.seed)
        name = "scripted jaw policy"
    else:
        from robotgammon.learning.policy import LeRobotPolicy
        from robotgammon.learning.recorder import DiceView
        from robotgammon.perception.render import Renderer, RenderStyle

        policy = LeRobotPolicy(args.policy, device=args.device)
        name = policy.name
        h, w = (int(v) for v in args.size.lower().split("x"))
        renderer = Renderer(geom)
        view = DiceView(renderer.cam, geom, size=(h, w))
        style = RenderStyle.randomize(rng)

        def frames():
            return {"observation.images.overhead": view(renderer.render(world.snapshot(), style, rng))}

    def locate():
        return [d.pos[:2].copy() for d in world.dice if d is not world.held]

    roller = GatedDiceRoller(rig.manip, policy, frames=frames, locate=locate, wall_clock=False)
    world.set_dice([1])
    t0 = time.time()
    for i in range(args.trials):
        world.dice[0].pos = np.array([*world._tray_spot(), 0.0])
        world.dice[0].cocked, world.dice[0].tilt = False, 0.0
        if rng.random() < 0.5:
            rig.ctl.park()
        roller.roll_dice(locate())
        a = roller.attempts[-1]
        print(f"trial {i + 1}: {a.outcome}{' -> fallback ' + a.fallback if a.fallback else ''} ({a.seconds:.1f} s)",
              flush=True)
    print()
    print(summary_text(name, roller))
    print(f"  ({time.time() - t0:.0f} s of computer time)")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"policy": name, "summary": roller.summary(),
                                   "attempts": [a.__dict__ for a in roller.attempts]}, indent=1, default=float))


if __name__ == "__main__":
    main()
