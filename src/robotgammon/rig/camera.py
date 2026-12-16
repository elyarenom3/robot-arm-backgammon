"""Opening the overhead camera, the same way everywhere.

The lens measurement only holds for one picture size, and cameras are free to ignore the
size I ask for, so everything that uses the camera opens it here and checks what it got.
"""

from __future__ import annotations

import sys

import numpy as np

from .config import RigConfig, RigSetupError


class CameraError(RigSetupError):
    """No camera, no picture, or not the picture I asked for."""


def camera_settings(cfg: RigConfig, device=None, size=None) -> dict:
    """What open_camera needs, from the config."""
    oc = cfg["cameras"]["overhead"]
    return {"device": oc.get("device", 0) if device is None else device,
            "size": tuple(int(v) for v in (size or oc.get("resolution", (1920, 1080)))),
            "fourcc": oc.get("fourcc", "MJPG"), "exposure": oc.get("exposure")}


def _device(device):
    """"1" on the command line means camera number 1, not a file called 1."""
    return int(device) if isinstance(device, str) and device.strip().isdigit() else device


def v4l2_exposure(exposure: float, platform: str = sys.platform) -> float:
    """Exposures in the config are powers of two of a second, the way Windows counts them
    (-6 is 1/64 s). Linux wants tenths of milliseconds."""
    return round(2.0**exposure * 10000.0) if platform.startswith("linux") and exposure < 0 else exposure


def open_camera(device=0, size: tuple[int, int] = (1920, 1080), fourcc: str | None = "MJPG",
                exposure: float | None = None, warmup: int = 5):
    """An opened cv2.VideoCapture, set up as far as the camera lets me."""
    import cv2

    device = _device(device)
    # On Linux the default backend can quietly be one that ignores the pixel format.
    v4l = sys.platform.startswith("linux") and isinstance(device, int)
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if v4l else cv2.VideoCapture(device)
    if not cap.isOpened():
        cap.release()
        raise CameraError(f"I can't open camera {device}. `python scripts/camera_check.py --list` shows the ones I can "
                          "(on a Mac, the terminal also has to be allowed to use the camera: System Settings, "
                          "Privacy & Security, Camera)")
    # The format goes first: big pictures only fit down a USB 2 cable compressed, and some
    # cameras only offer the big sizes once they've been told to compress. Macs ignore it.
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    # Auto exposure and autofocus wander between frames and wreck the colour model, so I
    # pin them when the camera lets me.
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_EXPOSURE, v4l2_exposure(float(exposure)))
    for _ in range(warmup):
        cap.read()
    return cap


def same_size(img: np.ndarray, size) -> bool:
    return (img.shape[1], img.shape[0]) == (int(size[0]), int(size[1]))


def need_size(img: np.ndarray, intr_size) -> None:
    """A lens measured at one size is wrong at any other."""
    if not same_size(img, intr_size):
        raise CameraError(f"the camera sends {img.shape[1]} x {img.shape[0]} pictures, but I measured its lens at "
                          f"{intr_size[0]} x {intr_size[1]}. Set cameras.overhead.resolution back to that, or run "
                          "`robotgammon rig camera --capture 20` again at the new size")
