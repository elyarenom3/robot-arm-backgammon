"""Write hardware/scad/rig_params.scad from the rig config, check that the printed parts
don't overlap each other or cover a marker, and render each one to STL.

    python scripts/make_parts.py                          # configs/rig.yaml, STLs in parts/
    python scripts/make_parts.py --config configs/local.yaml
    python scripts/make_parts.py --no-stl                 # just the params and the check

Rendering needs OpenSCAD on the PATH. The cup mount doesn't depend on the config: its
numbers are at the top of hardware/scad/cup_mount_m5.scad.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from robotgammon.rig.config import RigConfig  # noqa: E402
from robotgammon.rig.scad import overlaps, scad_params  # noqa: E402

SCAD = ROOT / "hardware" / "scad"
PARTS = ["dice_tower", "dice_tray", "bearoff_tray", "dice_cradle", "cup_mount_m5"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="overrides on top of configs/rig.yaml")
    ap.add_argument("--out", default=str(ROOT / "parts"))
    ap.add_argument("--no-stl", action="store_true")
    args = ap.parse_args()

    cfg = RigConfig.load(override=args.config)
    (SCAD / "rig_params.scad").write_text(scad_params(cfg))
    print(f"wrote {SCAD / 'rig_params.scad'}")
    bad = overlaps(cfg)
    for b in bad:
        print(f"problem: {b}")
    if args.no_stl:
        return 1 if bad else 0
    exe = shutil.which("openscad")
    if exe is None:
        print("no openscad on the PATH, so no STLs (https://openscad.org)")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        dst = out / f"{part}.stl"
        r = subprocess.run([exe, "--backend=manifold", "-o", str(dst), str(SCAD / f"{part}.scad")],
                           capture_output=True, text=True)
        ok = r.returncode == 0 and "ERROR" not in r.stderr
        print(f"{'ok  ' if ok else 'FAIL'} {dst}")
        if not ok:
            print(r.stderr)
            bad.append(part)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
