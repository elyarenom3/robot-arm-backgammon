"""The real rig, put together: arm, vacuum, overhead camera, calibration files,
perception, and the safety hook that pauses the arm when a hand gets near it.

Calibration lives in one folder (calibration_data/ by default, ignored by git):
  intrinsics.json   camera matrix and distortion   (robotgammon rig camera)
  arm_model.json    affine + GP placement errors    (robotgammon rig arm)
  gravity.json      how much the arm sags where     (robotgammon rig arm)
  calibrated_with.json   the settings that was all measured with
  tool.json         where the cup is                (scripts/measure_tool.py)
The camera's pose is not stored: I solve it from the four corner markers every time
the rig starts, so a nudged tripod costs nothing.

Device specs on the command line:
  --arm serial:/dev/ttyUSB0 | auto | wifi:192.168.4.1 | sim      (auto: find the USB port)
  --vacuum arm | relay:/dev/ttyUSB1 | serial:/dev/ttyUSB1 | sim
           (the arm's lamp socket, a USB relay, or the Nano with the pressure sensor)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..arm.controller import ArmController
from ..arm.driver import ArmDriver, RoArmM3
from ..arm.gravity import GravityModel
from ..arm.vacuum import ArmSwitchVacuum, RelayVacuum, SerialVacuum, SimVacuum, Vacuum
from ..calibration.camera import BoardCamera, Intrinsics
from ..calibration.fit import ErrorModel
from ..calibration.puck import Puck
from ..manip.primitives import Manipulator
from .camera import camera_settings, need_size
from .config import RigConfig, RigSetupError
from .geometry import BoardGeometry

CALIB_DIR = Path("calibration_data")


def connect_arm(spec: str, cfg: RigConfig | None = None):
    """(transport or None, driver) for an --arm spec. The config only matters to the
    simulated arm, which gets the hand it describes."""
    kind, _, where = spec.partition(":")
    if kind in ("serial", "auto"):
        from ..arm.transport import SerialTransport, find_arm_port

        try:
            where = where if where and where != "auto" else find_arm_port()
            t = SerialTransport(where)
        except (OSError, RuntimeError) as e:  # pyserial's errors are OSErrors
            raise RigSetupError(f"I can't open the arm's port: {e}") from e
        return t, _answering(t, where)
    if kind == "wifi":
        from ..arm.transport import WifiTransport

        t = WifiTransport(where)
        return t, _answering(t, where)
    if kind == "sim":
        from ..arm.sim import SimArm, SimArmParams

        return None, SimArm(SimArmParams() if cfg is None else SimArmParams.for_config(cfg))
    raise RigSetupError(f"unknown arm spec {spec!r} (serial:PORT, auto, wifi:HOST or sim)")


def _answering(t, where: str, tries: int = 3) -> RoArmM3:
    """The driver, once the arm has said something. Finding out now that it's the wrong
    port beats finding out from the first command that does nothing."""
    drv = RoArmM3(t)
    for _ in range(tries):
        try:
            drv.feedback()
            return drv
        except TimeoutError:
            continue
    t.close()
    raise RigSetupError(f"the arm isn't answering on that port ({where}). Is its 12 V supply on? Its board has two USB-C sockets and "
                        "only one of them talks, and only one program at a time can use it")


def connect_vacuum(spec: str, transport, cfg: RigConfig | None = None) -> Vacuum:
    """The vacuum for a --vacuum spec, switched off (whatever ran last may have died
    with the pump on)."""
    v = (cfg.get("vacuum") if cfg is not None else None) or {}
    waits = {"grip_wait": float(v.get("grip_wait", 0.3)), "release_wait": float(v.get("release_wait", 0.25))}
    kind, _, where = spec.partition(":")
    if kind == "serial":
        if not where:
            raise RigSetupError("which port is the Nano on? --vacuum serial:PORT")
        vac: Vacuum = SerialVacuum(where)
    elif kind == "relay":
        if not where:
            raise RigSetupError("which port is the relay on? --vacuum relay:PORT")
        vac = RelayVacuum(where, **waits)
    elif kind == "arm":
        if transport is None:
            raise RigSetupError("--vacuum arm needs a real arm connection")
        vac = ArmSwitchVacuum(transport, duty=int(v.get("duty", 255)), **waits)
    elif kind in ("sim", "none"):
        vac = SimVacuum(sensor=False)
    else:
        raise RigSetupError(f"unknown vacuum spec {spec!r} (arm, relay:PORT, serial:PORT or sim)")
    vac.release()
    return vac


def arm_mask(cam: BoardCamera, shape, tip_xyz, base_xy, shoulder_h: float, width_mm: float = 110.0) -> np.ndarray:
    """Pixels the arm itself covers: a thick band from the cup up the tool and along
    the forearm to the shoulder. The hand watcher ignores these, so the arm never
    mistakes itself for a hand. tip_xyz can be several tips (where the arm has been
    lately), and I mask all of them, a few centimetres apart at most."""
    import cv2

    tips = np.atleast_2d(np.asarray(tip_xyz, float))
    keep = [tips[-1]]
    for t in tips[-2::-1]:
        if np.linalg.norm(t - keep[-1]) > 30.0:
            keep.append(t)
    mask = np.zeros(shape[:2], np.uint8)
    for tip in keep:
        pts = np.array([tip, tip + np.array([0.0, 0.0, 120.0]), [base_xy[0], base_xy[1], shoulder_h + 120.0]])
        px = cam.project(pts)
        probe = cam.project(np.array([tip, tip + np.array([width_mm, 0.0, 0.0])]))
        w = max(3, int(np.linalg.norm(probe[1] - probe[0])))
        cv2.polylines(mask, [px.astype(np.int32)], False, 255, thickness=w)
        cv2.circle(mask, tuple(px[0].astype(int)), w, 255, -1)
    return mask


@dataclass
class LiveRig:
    cfg: RigConfig
    geom: BoardGeometry
    transport: object
    driver: ArmDriver
    vacuum: Vacuum
    ctl: ArmController
    manip: Manipulator
    table: object
    intr: Intrinsics
    cam: BoardCamera | None = None
    perception: object = None

    def close(self) -> None:
        for thing in (self.vacuum, self.driver, self.table):
            try:
                if hasattr(thing, "close"):
                    thing.close()
                elif hasattr(thing, "release"):
                    thing.release()
            except Exception:
                pass


def locate_board(table, intr: Intrinsics, cfg: RigConfig, tries: int = 15) -> BoardCamera:
    """Camera pose from the corner markers. I keep grabbing frames until all four are
    seen (or at least two, after a while)."""
    fid = cfg["fiducials"]
    layout = {int(k): tuple(v) for k, v in fid["markers"].items()}
    best = None
    for i in range(tries):
        img = table.capture()
        if img is None:
            continue
        need_size(img, intr.size)
        cam = BoardCamera.from_markers(img, intr, layout, float(fid["marker_size"]))
        if cam is None:
            continue
        if cam.markers_used >= len(layout):
            return cam
        if best is None or cam.markers_used > best.markers_used:
            best = cam
        if i > tries // 2 and best is not None:
            return best
    if best is None:
        raise RigSetupError("I can't see the corner markers. Is the camera pointing at the board? "
                            "`python scripts/camera_check.py` says what it sees")
    return best


def build_live_rig(cfg: RigConfig, arm: str, vacuum: str, calib_dir: Path = CALIB_DIR, camera: bool = True,
                   use_cnn: bool = True, need_arm_model: bool = True) -> LiveRig:
    from ..manager.table import CameraTable

    geom = BoardGeometry(cfg)
    calib_dir = Path(calib_dir)
    intr_path = calib_dir / "intrinsics.json"
    if camera and not intr_path.exists():
        raise RigSetupError(f"no camera calibration at {intr_path}: run `robotgammon rig camera` first")
    transport, driver = connect_arm(arm, cfg)
    ctl = ArmController.from_config(cfg, driver)
    model_path = calib_dir / "arm_model.json"
    if model_path.exists():
        ctl.correction = ErrorModel.load(model_path).correction
    elif need_arm_model:
        raise RigSetupError(f"no arm calibration at {model_path}: run `robotgammon rig arm` first")
    grav = calib_dir / "gravity.json"
    if grav.exists():
        import json

        ctl.gravity = GravityModel.from_dict(json.loads(grav.read_text()))
    vac = connect_vacuum(vacuum, transport, cfg)
    manip = Manipulator(ctl, vac, geom)
    rig = LiveRig(cfg, geom, transport, driver, vac, ctl, manip, None, None)
    if not camera:
        return rig
    cs = camera_settings(cfg)
    rig.table = CameraTable(geom, manip, cs["device"], cs["size"], cs["exposure"], fourcc=cs["fourcc"])
    rig.intr = Intrinsics.load(intr_path)
    return attach_camera(rig, use_cnn=use_cnn)


def attach_camera(rig: LiveRig, use_cnn: bool = True, watch_hands: bool = True,
                  mask_seconds: float = 0.5) -> LiveRig:
    """Find the board in the camera, build perception on it and hook the hand watcher
    into the arm. Needs rig.table and rig.intr; the simulator tests call this with a
    rendering table, which is how the real calibration path gets exercised without a rig.

    mask_seconds: how far behind its commands the arm can show up in a frame (camera
    latency plus the arm trailing its setpoints). Too short and the arm sees itself as
    a hand in its own way, holds, and never moves again."""
    from ..perception.pipeline import Perception

    ctl = rig.ctl
    ctl.park()
    rig.cam = locate_board(rig.table, rig.intr, rig.cfg)
    print(f"camera pose from {rig.cam.markers_used} markers, reprojection error {rig.cam.reproj_px:.2f} px")
    if rig.cam.reproj_px > 0.0015 * rig.intr.size[0]:  # 3 px in a 1920-wide picture
        print("That's a lot: a marker has moved, or it isn't where configs/rig.yaml says. `python scripts/camera_check.py` "
              "can tell which")
    per = Perception(rig.geom, rig.cam, use_cnn=use_cnn)
    rig.perception = per
    if watch_hands:
        if hasattr(rig.table, "start_stream"):
            rig.table.start_stream()  # so the hand check never waits for the camera
        watch_for_hands(ctl, per.hands, rig.cam, rig.table.latest, mask_seconds,
                        frame_age=lambda: getattr(rig.table, "last_age", 0.0))
    return rig


def watch_for_hands(ctl, hands, cam: BoardCamera, capture, mask_seconds: float = 0.5,
                    frame_age=None) -> None:
    """Make the arm look before it moves: ctl.is_clear grabs a frame and asks the hand
    watcher, with the arm itself (wherever it has been lately) masked out.

    `capture` is asked five times a second while the arm moves, so it should hand over
    the newest frame rather than wait for the next (Table.latest). That frame can be up
    to a frame period old, and the arm in it that much further behind, so `frame_age()`
    (seconds) is added to the stretch of trail I mask."""
    shape = (int(cam.intr.size[1]), int(cam.intr.size[0]))
    mount = ctl.mount

    def current_mask():
        tips = ctl.recent_positions(mask_seconds + (frame_age() if frame_age is not None else 0.0))
        if len(tips) == 0:
            return None
        return arm_mask(cam, shape, tips, mount.base_xy, mount.shoulder_height)

    look = hands.make_is_clear(capture, current_mask)
    hands.arm_mask = current_mask

    def is_clear(path_xy: np.ndarray) -> bool:
        ok = look(path_xy)
        # Say what's in the way, so a hold can be explained (and a false one debugged).
        ctl.blocked_by = [] if ok else [r.mean(axis=0) for r in hands.last_regions
                                        if not hands.path_clear(path_xy, [r])]
        return ok

    ctl.is_clear = is_clear


# ---------------------------------------------------------------------- calibration on the real rig
def puck_observer(rig: LiveRig, start_xy) -> Puck:
    """observe(c) for the calibration: carry a checker to c, get out of the way and ask the
    camera where it landed. That's what matters in a game, whatever the tool's tilt."""
    def look():
        img = rig.table.capture()
        if rig.ctl.is_clear is not None:
            # A calm table becomes the hand watcher's reference, so that a quarter of an
            # hour of slowly changing daylight doesn't turn into a hand.
            rig.perception.hands.watch(img)
        return rig.perception.detector.detect(img)

    return Puck(rig.geom, rig.manip, look, start_xy)


def calibration_z(geom: BoardGeometry, manip: Manipulator) -> float:
    """The commanded tip height when putting a checker down on the board."""
    return geom.ct + manip.h.place_clearance
