"""Scripted dice-skill demonstrations on the simulated table, saved as a LeRobot v3 dataset.

The usual way to stretch a few real teleoperated demos is to co-train with scripted
ones in MuJoCo, with domain randomisation. My simulator already has the arm (sag,
stiction and all), the tray, the tower and a camera renderer, so I do it there: the
scripted jaw policy rolls one die at a time, the rendered overhead view is cropped to
the dice corner, lighting and camera noise change every episode, and only the attempts
that got the die down the tower are kept.

    python scripts/sim_dice_demos.py --episodes 60 --out datasets/sim-dice

Then train on it (alone, or mixed with the real demos), e.g.
    lerobot-train --dataset.repo_id=local/robotgammon-sim-dice --dataset.root=datasets/sim-dice \\
        --policy.type=act --output_dir=outputs/act-sim-dice
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from robotgammon.learning import GatedDiceRoller, ScriptedJawPolicy
from robotgammon.learning.recorder import DiceView, LeRobotRecorder
from robotgammon.perception.render import Renderer, RenderStyle
from robotgammon.sim.rig import build_sim_rig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60, help="successful demos to keep")
    ap.add_argument("--out", default="datasets/sim-dice")
    ap.add_argument("--repo-id", default="local/robotgammon-sim-dice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=1.0, help="mm of error in where the script thinks the die is")
    ap.add_argument("--size", default="240x320", help="image height x width")
    ap.add_argument("--max-tries", type=int, default=0, help="give up after this many attempts (0: 3 x episodes)")
    args = ap.parse_args()
    h, w = (int(v) for v in args.size.lower().split("x"))
    rig = build_sim_rig(seed=args.seed)
    world, geom = rig.world, rig.geom
    rng = np.random.default_rng(args.seed)
    renderer = Renderer(geom)
    view = DiceView(renderer.cam, geom, size=(h, w))
    rec = LeRobotRecorder(root=args.out, repo_id=args.repo_id, fps=int(rig.ctl.limits.rate_hz),
                          images={"overhead": (h, w)})
    style = {"s": RenderStyle.randomize(rng)}

    def frames():
        return {"observation.images.overhead": view(renderer.render(world.snapshot(), style["s"], rng))}

    def locate():
        return [d.pos[:2].copy() for d in world.dice if d is not world.held]

    policy = ScriptedJawPolicy(geom, die_size=world.die_size, noise=args.noise, seed=args.seed)
    roller = GatedDiceRoller(rig.manip, policy, frames=frames, locate=locate, recorder=rec, wall_clock=False)
    world.set_dice([1])
    tries = args.max_tries or 3 * args.episodes
    t0 = time.time()
    while rec.episodes < args.episodes and len(roller.attempts) < tries:
        style["s"] = RenderStyle.randomize(rng)  # new light, new noise, every episode
        world.dice[0].pos = np.array([*world._tray_spot(), 0.0])
        world.dice[0].cocked, world.dice[0].tilt = False, 0.0
        if rng.random() < 0.5:
            rig.ctl.park()  # start from the parking spot half the time, like in a game
        roller.roll_dice(locate())
        a = roller.attempts[-1]
        print(f"try {len(roller.attempts)}: {a.outcome} in {a.seconds:.1f} s ({a.steps} frames); "
              f"kept {rec.episodes}/{args.episodes}", flush=True)
    rec.close()
    s = roller.summary()
    print(f"\n{rec.episodes} episodes in {args.out} after {s['attempts']} tries "
          f"({100 * s['learned_rate']:.0f}% of scripted tries worked) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
