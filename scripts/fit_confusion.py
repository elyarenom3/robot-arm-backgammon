"""Measure the checker detector on rendered boards and fit the confusion model the
state estimator uses.

    python scripts/fit_confusion.py --scenes 150 --out src/robotgammon/data/confusion.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from robotgammon.core.sampling import random_positions
from robotgammon.perception.board_state import ConfusionModel, Observation, visible_counts
from robotgammon.perception.detect import CheckerDetector
from robotgammon.perception.render import Renderer, RenderStyle, default_camera
from robotgammon.sim.rig import build_sim_rig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sloppiness", type=float, default=2.5)
    ap.add_argument("--out", default="src/robotgammon/data/confusion.json")
    args = ap.parse_args()
    rig = build_sim_rig(seed=args.seed, calibrate_arm=False)
    rig.ctl.park()
    w = rig.world
    rng = np.random.default_rng(args.seed)
    pairs = []
    cams = {}
    for i, pos in enumerate(random_positions(args.scenes, seed=args.seed + 7)):
        k = int(rng.integers(0, 6))
        if k not in cams:
            r = Renderer(rig.geom, default_camera(seed=k))
            cams[k] = (r, CheckerDetector(rig.geom, r.cam))
        r, det = cams[k]
        w.set_position(pos.me, pos.opp, sloppiness=args.sloppiness)
        img = r.render(w.snapshot(), RenderStyle.randomize(rng), rng)
        obs = Observation.from_detections(det.detect(img), rig.geom)
        vis = visible_counts(pos.me, pos.opp, rig.geom)
        for key, v in vis.items():
            pairs.append((key[0], v, obs.counts.get(key, (0, 0))))
        if (i + 1) % 25 == 0:
            print(f"{i + 1} scenes")
    model = ConfusionModel.fit(pairs)
    exact = np.mean([v == o for _, v, o in pairs])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = model.to_dict()
    d["fitted_on"] = {"scenes": args.scenes, "regions": len(pairs), "regions_exact": float(exact),
                      "sloppiness_mm": args.sloppiness}
    out.write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
