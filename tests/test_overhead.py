"""Opening the overhead camera."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import needs_cv2

pytestmark = needs_cv2


class Cap:
    """A camera that remembers what it was asked, in order."""

    def __init__(self, opened=True):
        self.asked, self.opened, self.released = [], opened, False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.asked.append((prop, value))
        return True

    def read(self):
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.released = True


def test_compression_is_asked_for_before_the_size(monkeypatch):
    import cv2

    from robotgammon.rig.camera import open_camera

    cap, devices = Cap(), []
    monkeypatch.setattr(cv2, "VideoCapture", lambda d, *_: devices.append(d) or cap)
    open_camera("2", (2592, 1944), "MJPG", -6)
    asked = [p for p, _ in cap.asked]
    assert devices == [2]  # "2" is camera number 2, not a file
    assert asked.index(cv2.CAP_PROP_FOURCC) < asked.index(cv2.CAP_PROP_FRAME_WIDTH) < asked.index(cv2.CAP_PROP_FRAME_HEIGHT)
    assert (cv2.CAP_PROP_FRAME_WIDTH, 2592) in cap.asked and (cv2.CAP_PROP_FRAME_HEIGHT, 1944) in cap.asked


def test_no_camera_says_so(monkeypatch):
    import cv2

    from robotgammon.rig.camera import CameraError, open_camera

    cap = Cap(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    with pytest.raises(CameraError, match="can't open camera 3"):
        open_camera(3)
    assert cap.released


def test_linux_counts_exposure_in_tenths_of_milliseconds():
    from robotgammon.rig.camera import v4l2_exposure

    assert v4l2_exposure(-6, "linux") == 156  # 1/64 s
    assert v4l2_exposure(-6, "win32") == -6
    assert v4l2_exposure(200, "linux") == 200


def test_a_lens_only_holds_for_its_own_picture_size():
    from robotgammon.rig.camera import CameraError, need_size

    need_size(np.zeros((1080, 1920, 3)), (1920, 1080))
    with pytest.raises(CameraError, match="1280 x 720"):
        need_size(np.zeros((720, 1280, 3)), (1920, 1080))
