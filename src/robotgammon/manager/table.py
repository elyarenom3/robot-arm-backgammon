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

    @abc.abstractmethod
    def capture(self) -> np.ndarray | None:
        """A fresh overhead frame (None when perception doesn't need images)."""

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    def execute(self, transfers: list[Transfer], executor: Executor) -> list:
        return executor.run(transfers)

    def robot_roll(self, dice_xy: list) -> int:
        return self.manip.roll_dice(dice_xy)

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

    def capture(self) -> np.ndarray | None:
        # Drop buffered frames so I see the table as it is now, not 100 ms ago.
        for _ in range(2):
            self.cap.grab()
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        self.cap.release()
