"""The physical table as the game manager sees it: take a picture, move checkers,
roll the dice, move the cube. One implementation drives the simulator, the other the
real camera and arm."""

from __future__ import annotations

import abc
import time

import numpy as np

from ..manip.executor import Executor
from ..manip.planner import Transfer
from ..manip.primitives import Manipulator
from ..rig.geometry import BoardGeometry


class Table(abc.ABC):
    geom: BoardGeometry
    manip: Manipulator
    last_age: float = 0.0  # how old the frame latest() last handed over was, in seconds

    @abc.abstractmethod
    def capture(self) -> np.ndarray | None:
        """A fresh overhead frame (None when perception doesn't need images)."""

    def latest(self) -> np.ndarray | None:
        """The newest frame there is, without waiting for another, if this table can do
        that. The hand check before every arm step uses it: waiting for a frame taken
        after the question costs up to a frame period each time, five times a second."""
        self.last_age = 0.0
        return self.capture()

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    def execute(self, transfers: list[Transfer], executor: Executor) -> list:
        return executor.run(transfers)

    def robot_roll(self, dice_xy: list) -> int:
        # The learned dice skill, if one is plugged in (it falls back to suction itself).
        roller = getattr(self, "dice_roller", None) or self.manip
        return roller.roll_dice(dice_xy)

    def move_cube(self, src: str, dst: str, src_xy=None) -> bool:
        return self.manip.move_cube(src, dst, src_xy)

    def park(self) -> None:
        self.manip.park()


class CameraTable(Table):
    """The real rig: an OpenCV camera and a Manipulator on the real arm."""

    def __init__(self, geom: BoardGeometry, manip: Manipulator, device: int | str = 0,
                 resolution: tuple[int, int] = (1920, 1080), exposure: float | None = None, warmup: int = 5):
        import cv2

        self.geom = geom
        self.manip = manip
        self.cap = cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        # Auto exposure and autofocus wander between frames and wreck the colour model,
        # so I pin them when the camera lets me.
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if exposure is not None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        for _ in range(warmup):
            self.cap.read()
        self._stream = None

    def start_stream(self) -> None:
        """Read the camera continuously on a thread and keep the newest frame. A policy
        or a recorder running at 30 Hz needs every frame; the game doesn't, but it
        gets fresher ones this way too."""
        import threading

        if self._stream is not None:
            return
        self._cond = threading.Condition()
        self._frame, self._seq, self._frame_t = None, 0, 0.0
        self._stream = threading.Thread(target=self._pump, name="camera", daemon=True)
        self._stream.start()

    def _pump(self) -> None:
        while self._stream is not None:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)  # a camera that has gone away; don't spin on it
                continue
            with self._cond:
                self._frame, self._seq, self._frame_t = frame, self._seq + 1, time.monotonic()
                self._cond.notify_all()

    def latest(self, max_age: float = 0.25) -> np.ndarray | None:
        """The newest frame without waiting, when streaming and the stream is alive."""
        if self._stream is None:
            return self.capture()
        with self._cond:
            age = time.monotonic() - self._frame_t
            if self._frame is not None and age <= max_age:
                self.last_age = age
                return self._frame
        self.last_age = 0.0
        return self.capture()  # the camera has stalled: wait for a real one

    def capture(self) -> np.ndarray | None:
        if self._stream is not None:
            # A frame that was exposed after I asked, not one already in flight.
            with self._cond:
                seq = self._seq
                self._cond.wait_for(lambda: self._seq >= seq + 2, timeout=1.0)
                return None if self._frame is None else self._frame.copy()
        # Drop buffered frames so I see the table as it is now, not 100 ms ago.
        for _ in range(2):
            self.cap.grab()
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        t, self._stream = self._stream, None
        if t is not None:
            t.join(timeout=1.0)
        self.cap.release()
