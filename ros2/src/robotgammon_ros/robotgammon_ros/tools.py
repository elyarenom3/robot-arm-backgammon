"""Small command-line helpers that go with the nodes."""

from __future__ import annotations

import argparse
from pathlib import Path


def camera_info_from_intrinsics(argv=None) -> int:
    """Write the camera calibration from `robotgammon rig camera` in the YAML format
    camera drivers load through camera_info_url, so /camera/camera_info carries it."""
    from robotgammon.calibration.camera import Intrinsics

    from .convert import camera_info_yaml

    ap = argparse.ArgumentParser(description=camera_info_from_intrinsics.__doc__)
    ap.add_argument("intrinsics", nargs="?", default="calibration_data/intrinsics.json")
    ap.add_argument("--out", default="calibration_data/camera_info.yaml")
    ap.add_argument("--name", default="overhead")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.write_text(camera_info_yaml(Intrinsics.load(args.intrinsics), args.name))
    print(f"wrote {out}; use camera_info_url:=file://{out.resolve()}")
    return 0
