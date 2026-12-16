"""Switch the suction on and off, and see whether the arm copes.

    python scripts/suction_test.py on            # until you press enter
    python scripts/suction_test.py off           # off, and can I talk to the arm at all?
    python scripts/suction_test.py pulse 2       # on for two seconds
    python scripts/suction_test.py cycles 30     # thirty grips, watching the arm's supply
    python scripts/suction_test.py cycles 30 --duty 200
    python scripts/suction_test.py --relay /dev/ttyUSB1 cycles 30

The arm doesn't move for any of these.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robotgammon.bench import suction  # noqa: E402
from robotgammon.bench.link import bench_config, connect  # noqa: E402
from robotgammon.rig.config import RigSetupError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["on", "off", "pulse", "cycles"])
    ap.add_argument("n", nargs="?", type=float, help="seconds for pulse (2), how many for cycles (30)")
    ap.add_argument("--duty", type=int, default=None, help="power on the lamp socket, 0 to 255 (default: vacuum.duty)")
    ap.add_argument("--relay", default=None, help="the pump's on a USB relay on this port instead")
    ap.add_argument("--port", default=None, help="the arm's USB port (default: I find it)")
    args = ap.parse_args(argv)

    vac = drv = None
    try:
        cfg = bench_config()
        # With a relay the arm has nothing to do with it, unless I'm told where it is.
        drv, vac = connect(args.port, args.relay, cfg, args.duty, need_arm=args.relay is None or args.port is not None)
        watching = suction.watch(drv)
        if args.what == "off":
            suction.say_volts(drv)
            print("off")
        elif args.what == "on":
            suction.switch_on(drv, vac, input)
        elif args.what == "pulse":
            suction.pulse(drv, vac, 2.0 if args.n is None else args.n)
        else:
            n = 30 if args.n is None else int(args.n)
            got = suction.cycles(drv, vac, n, watching=watching)
            print(suction.verdict(got, args.relay is not None, int(cfg["vacuum"]["duty"])))
            return 0 if got.ok else 1
        return 0
    except RigSetupError as e:
        print(e)
        return 1
    except KeyboardInterrupt:
        print("\noff")
        return 130
    finally:
        if vac is not None:
            vac.close()
        if drv is not None:
            drv.close()


if __name__ == "__main__":
    sys.exit(main())
