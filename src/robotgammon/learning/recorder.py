"""Writing what the arm did as a LeRobot v3 dataset.

Each frame is the arm's state, the action it was given next, and a camera image, at a
fixed rate. Episodes are whole skill attempts. The format is LeRobot's own (parquet
plus MP4 per camera), so `lerobot-train` reads it as is, and so does anything else
that reads LeRobot datasets.

The overhead camera sees the whole table at 1080p. A policy only needs the tray and
the tower, so DiceView crops that corner out (with the tower's full height, which
leans outwards in the image) and scales it down.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .skill import STATE_NAMES


def features(images: dict[str, tuple[int, int]], use_videos: bool = True) -> dict:
    f = {
        "observation.state": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)},
        "action": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)},
    }
    for key, (h, w) in images.items():
        f[f"observation.images.{key}"] = {"dtype": "video" if use_videos else "image", "shape": (h, w, 3),
                                          "names": ["height", "width", "channels"]}
    return f


def _fit(img: np.ndarray, h: int, w: int) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.shape[:2] != (h, w):
        import cv2

        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img.astype(np.uint8))


class DiceView:
    """The dice tray and tower out of an overhead frame, as an RGB image of fixed size."""

    def __init__(self, cam, geom, size: tuple[int, int] = (240, 320), pad: float = 25.0, bgr: bool = True):
        x0, y0, x1, y1 = geom.dice_tray()
        m = geom.tower_mouth()
        xs = [x0 - pad, x1 + pad, m.x - 65.0, m.x + 65.0]
        ys = [y0 - 85.0 - pad, y1 + pad]
        corners = np.array([[x, y, z] for x in (min(xs), max(xs)) for y in (min(ys), max(ys)) for z in (0.0, m.z + 30.0)])
        uv = np.asarray(cam.project(corners), float)
        self.u0, self.v0 = np.floor(uv.min(axis=0)).astype(int)
        self.u1, self.v1 = np.ceil(uv.max(axis=0)).astype(int)
        self.size = size
        self.bgr = bgr

    def __call__(self, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None:
            return None
        hh, ww = frame.shape[:2]
        u0, v0 = max(0, self.u0), max(0, self.v0)
        u1, v1 = min(ww, self.u1), min(hh, self.v1)
        crop = frame[v0:v1, u0:u1]
        if self.bgr and crop.ndim == 3:
            crop = crop[:, :, ::-1]  # OpenCV frames are BGR; datasets and policies want RGB
        return _fit(crop, *self.size)


class LeRobotRecorder:
    """Episodes of (state, action, images) into a LeRobot v3 dataset.

    `dataset` is for tests; normally I create a real LeRobotDataset at `root`."""

    def __init__(self, root: str | Path | None = None, repo_id: str = "local/robotgammon-dice", fps: int = 30,
                 images: dict[str, tuple[int, int]] | None = None, robot_type: str = "roarm_m3",
                 use_videos: bool = True, dataset=None):
        self.images = {"overhead": (240, 320)} if images is None else dict(images)
        if dataset is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            dataset = LeRobotDataset.create(repo_id, fps, features(self.images, use_videos), root=root,
                                            robot_type=robot_type, use_videos=use_videos)
        self.ds = dataset
        self.task = ""
        self.recording = False
        self.frames = 0
        self.episodes = 0
        self.dropped = 0
        self._last: dict[str, np.ndarray] = {}

    def start(self, task: str) -> None:
        if self.recording:
            self.end(keep=False)
        self.task = task
        self.recording = True
        self.frames = 0
        self._last = {}

    def add(self, state, action, images: dict | None = None) -> None:
        if not self.recording:
            return
        frame = {"observation.state": np.asarray(state, np.float32).reshape(-1),
                 "action": np.asarray(action, np.float32).reshape(-1), "task": self.task}
        for key, (h, w) in self.images.items():
            img = (images or {}).get(f"observation.images.{key}")
            if img is None:
                # A missed capture: repeat the last frame rather than lose the step.
                img = self._last.get(key)
            img = np.zeros((h, w, 3), np.uint8) if img is None else _fit(img, h, w)
            self._last[key] = img
            frame[f"observation.images.{key}"] = img
        self.ds.add_frame(frame)
        self.frames += 1

    def end(self, keep: bool = True) -> None:
        if not self.recording:
            return
        self.recording = False
        if self.frames == 0:
            return
        if keep:
            self.ds.save_episode()
            self.episodes += 1
        else:
            self.ds.clear_episode_buffer()
            self.dropped += 1

    def close(self) -> None:
        self.end(keep=False)
        self.ds.finalize()


class GameRecorder:
    """Every robot action in a game as an episode: each checker move ("move checkers:
    13/7 8/7") and each roll of the dice. So every game played becomes training data.

    The state is the previous command rather than a feedback read: asking the arm where
    it is costs as long as a command does, and doing it 30 times a second would halve
    how fast the arm moves. The action is the command itself."""

    def __init__(self, recorder: LeRobotRecorder, ctl, frames=None):
        self.rec = recorder
        self.ctl = ctl
        self.frames = frames  # () -> {"observation.images.<name>": image}, or None
        self.prev = None
        self.gripper = float(getattr(ctl.driver, "gripper", 3.14))
        ctl.on_send.append(self._on_send)

    def attach(self, manager) -> GameRecorder:
        manager.listeners.append(self.on_event)
        return self

    def on_event(self, event: str, payload: dict) -> None:
        if event == "robot_moving":
            self._start(f"move checkers: {payload.get('play', '')}")
        elif event == "robot_rolling":
            self._start("roll the dice down the tower")
        elif (event == "move" and payload.get("by") == "robot") or (event == "roll" and payload.get("by") == "robot") \
                or event in ("opening", "game_over"):
            self.rec.end(keep=True)

    def _start(self, task: str) -> None:
        self.rec.start(task)  # drops anything still open: it never finished
        self.prev = None

    def _on_send(self, current, gripper) -> None:
        if gripper is not None:
            self.gripper = float(gripper)
        if not self.rec.recording:
            return
        action = np.array([current[0], current[1], current[2], current[3], self.ctl.roll, self.gripper], np.float32)
        state = action if self.prev is None else self.prev
        self.rec.add(state, action, self.frames() if self.frames is not None else None)
        self.prev = action

    def close(self) -> None:
        if self._on_send in self.ctl.on_send:
            self.ctl.on_send.remove(self._on_send)
        self.rec.close()


__all__ = ["DiceView", "GameRecorder", "LeRobotRecorder", "features"]
