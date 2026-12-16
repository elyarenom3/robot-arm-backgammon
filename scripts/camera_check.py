"""Find the overhead camera, aim it, and check what it sees.

    python scripts/camera_check.py --list          # a picture from every camera: cam0.jpg, cam1.jpg ...
    python scripts/camera_check.py --watch         # once a second, while I move it about
    python scripts/camera_check.py                 # check it once, properly
    python scripts/camera_check.py --image a.jpg   # check a photo instead

It saves camera_check.jpg each time, with what it needs to see drawn in green, or in red
where it's cut off. The camera and the picture size come from cameras.overhead in my
settings, unless I say otherwise with --device and --size.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from robotgammon.bench import aim  # noqa: E402
from robotgammon.bench.link import bench_config  # noqa: E402
from robotgammon.calibration.camera import Intrinsics  # noqa: E402
from robotgammon.rig.camera import CameraError, camera_settings, open_camera, same_size  # noqa: E402
from robotgammon.rig.config import RigSetupError  # noqa: E402


def picture_size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().replace(",", "x").split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("like this: 1920x1080") from None
    return w, h


def grab(cap, tries: int = 10):
    for _ in range(tries):
        ok, img = cap.read()
        if ok and img is not None:
            return img
    raise CameraError("the camera opened but doesn't send a picture. Is another program using it, or is the cable loose?")


def list_cameras(args, cfg) -> int:
    n = 0
    for i in range(6):
        try:
            cap = open_camera(**camera_settings(cfg, i, args.size), warmup=10)
        except CameraError:
            continue
        try:
            img = grab(cap)
        except CameraError:
            print(f"camera {i}: opens, but sends no picture")
            continue
        finally:
            cap.release()
        cv2.imwrite(f"cam{i}.jpg", img)
        n += 1
        print(f"camera {i}: {img.shape[1]} x {img.shape[0]} -> cam{i}.jpg" + (" (it's black)" if img.mean() < 5 else ""))
    if not n:
        print("I found no camera that sends a picture. On a Mac, the terminal needs to be allowed to use the camera: System "
              "Settings, Privacy & Security, Camera")
        return 1
    print("Open those: the one looking down at the board is cameras.overhead.device")
    return 0


def lens(args, shape) -> tuple[Intrinsics, bool, str]:
    """The lens as measured, if I have that for this picture size; a guess otherwise."""
    h, w = shape[:2]
    path = Path(args.calib) / "intrinsics.json"
    if args.hfov is None and path.exists():
        intr = Intrinsics.load(path)
        if tuple(intr.size) == (w, h):
            return intr, True, "lens measured"
        return Intrinsics.guess(w, h, 79.0), False, (f"lens measured at {intr.size[0]} x {intr.size[1]}, so not for this size: "
                                                     "run `robotgammon rig camera --capture 20` again")
    if args.hfov is None:
        return Intrinsics.guess(w, h, 79.0), False, "lens guessed from the spec"
    return Intrinsics.guess(w, h, args.hfov), False, f"lens guessed ({args.hfov:g}° wide)"


def check(img: np.ndarray, args, cfg, asked=None) -> tuple[aim.Look, str]:
    intr, measured, says = lens(args, img.shape)
    o = aim.look(img, cfg, intr, measured)
    if asked is not None and not same_size(img, asked):
        o.problems.insert(0, f"I asked for {asked[0]} x {asked[1]} and got {img.shape[1]} x {img.shape[0]}: put the size it "
                             f"really sends in the settings (cameras.overhead.resolution: [{img.shape[1]}, {img.shape[0]}])")
    cv2.imwrite(args.out, aim.draw(img, o, cfg))
    return o, says


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="try cameras 0 to 5 and save a picture from each")
    ap.add_argument("--watch", action="store_true", help="keep checking, once a second, until Ctrl+C")
    ap.add_argument("--image", default=None, help="check a photo instead of the camera")
    ap.add_argument("--device", default=None, help="which camera (default: cameras.overhead.device)")
    ap.add_argument("--size", type=picture_size, default=None, help="like 1920x1080 (default: cameras.overhead.resolution)")
    ap.add_argument("--hfov", type=float, default=None, help="how wide the lens is, in degrees, if it isn't measured yet (79)")
    ap.add_argument("--calib", default="calibration_data", help="where the measured lens is")
    ap.add_argument("--out", default="camera_check.jpg")
    args = ap.parse_args(argv)
    cap = None
    try:
        cfg = bench_config()
        if args.list:
            return list_cameras(args, cfg)
        if args.image:
            img = cv2.imread(args.image)
            if img is None:
                raise CameraError(f"I can't read {args.image}")
            o, says = check(img, args, cfg)
            print(f"picture: {o.size[0]} x {o.size[1]}, {says}")
            print("\n".join(o.lines()))
            return 0 if o.ok else 1
        want = camera_settings(cfg, args.device, args.size)
        cap = open_camera(**want)
        if args.watch:
            print("Ctrl+C when it's right")
            while True:
                t0 = time.monotonic()
                for _ in range(4):
                    cap.grab()  # what's been waiting in the buffer is old
                print(check(grab(cap), args, cfg, want["size"])[0].short(), flush=True)
                time.sleep(max(0.0, 1.0 - (time.monotonic() - t0)))
        img, t0 = grab(cap), time.monotonic()
        for _ in range(10):
            cap.grab()
        fps = 10 / max(1e-3, time.monotonic() - t0)
        o, says = check(grab(cap), args, cfg, want["size"])
        print(f"picture: {o.size[0]} x {o.size[1]} at {fps:.0f} frames a second, {says}")
        print("\n".join(o.lines()))
        print(f"(what I saw is in {args.out})")
        return 0 if o.ok else 1
    except RigSetupError as e:
        print(e)
        return 1
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    sys.exit(main())
