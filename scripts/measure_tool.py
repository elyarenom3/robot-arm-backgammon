"""Find out exactly where the suction cup is on the gripper.

    python scripts/measure_tool.py                              # just tell me
    python scripts/measure_tool.py --write configs/local.yaml   # and put it in my settings

Tape a sheet of paper to the board about 25 cm in front of the arm's base and make a small
dot on it. The motors go off, and you touch the dot with the cup six ways: the lip just
resting on the paper round the dot, the folds not squashed. Twist the gripper so that the
cup is on its far side, away from the base: that's how it works afterwards.

Nothing gets written unless the six agree with each other.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robotgammon.bench import measure  # noqa: E402
from robotgammon.bench.link import bench_config, connect  # noqa: E402
from robotgammon.bench.localfile import set_numbers  # noqa: E402
from robotgammon.rig.config import RigSetupError  # noqa: E402


def run(drv, write: str | None, calib: str, any_roll: bool = False, ask=input, prompt=measure.live_prompt) -> int:
    print("Twist the gripper, once it's limp, so that the cup is on the far side from the base: the twist should read\n"
          "about 90. Then for each pose rest the cup's lip on the dot, without squashing the folds.\n")
    with measure.Limp(drv, ask):
        joints = measure.touch_the_dot(drv, prompt)
        fit = measure.fit_tool(joints)
        print()
        for line in measure.report(fit):
            print(line)
    print()
    bad = fit.problems(any_roll)
    for line in bad:
        print(f"! {line}")
    if bad:
        print("nothing written. Have another go, slower")
        return 1
    if write is None:
        print("(--write configs/local.yaml puts that in my settings)")
        return 0
    old = set_numbers(write, {"tool.down": round(fit.down, 1), "tool.radial": round(fit.radial, 1),
                              "tool.roll_deg": float(round(fit.roll))})
    measure.keep_record(fit, calib)
    print(f"wrote tool.down and tool.radial into {write}, and tool.roll_deg, which belongs with them"
          + (f" (the old file is {old})" if old else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", default=None, metavar="FILE", help="put the answer in this settings file")
    ap.add_argument("--port", default=None, help="the arm's USB port (default: I find it)")
    ap.add_argument("--calib", default="calibration_data", help="where I keep a note of what I measured")
    ap.add_argument("--any-roll", action="store_true", help="accept the gripper turned any way round")
    args = ap.parse_args(argv)
    drv = None
    try:
        drv, vac = connect(args.port, None, bench_config())
        return run(drv, args.write, args.calib, args.any_roll, ask=input)
    except RigSetupError as e:
        print(e)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nnothing written")
        return 130
    finally:
        if drv is not None:
            drv.close()


if __name__ == "__main__":
    sys.exit(main())
