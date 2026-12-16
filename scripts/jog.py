"""Drive the cup around by typing, to measure things and try picks.

    python scripts/jog.py
    python scripts/jog.py --relay /dev/ttyUSB1     # the pump's on a USB relay
    python scripts/jog.py --gripper 2.9            # hold the jaw a bit open

Then at the prompt, for example:

    go 250 0 -100 90     above the board, pointing straight down
    feel                 then enter, enter, enter until a sheet of paper drags
    g    z+30            grip and lift
    ?                    everything else

Nothing moves until I'm told to. It only knows where the cup is once tool.down and
tool.radial are right, so scripts/measure_tool.py comes first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robotgammon.bench.jog import Jog, Refused  # noqa: E402
from robotgammon.bench.link import bench_config, connect  # noqa: E402
from robotgammon.rig.config import RigSetupError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None, help="the arm's USB port (default: I find it)")
    ap.add_argument("--relay", default=None, help="the pump's on a USB relay on this port")
    ap.add_argument("--gripper", type=float, default=None, help="jaw angle while I move (default: tool.gripper_hold)")
    args = ap.parse_args(argv)
    vac = drv = None
    try:
        cfg = bench_config()
        drv, vac = connect(args.port, args.relay, cfg)
        t = cfg["tool"]
        print(f"cup at tool.down {t['down']:g}, tool.radial {t['radial']:g}, wrist turned to {t['roll_deg']:g}")
        Jog.make(cfg, drv, vac, args.gripper, ask=input).run()
        return 0
    except (RigSetupError, Refused) as e:
        print(e)
        return 1
    finally:
        if vac is not None:
            vac.close()
        if drv is not None:
            drv.close()


if __name__ == "__main__":
    sys.exit(main())
