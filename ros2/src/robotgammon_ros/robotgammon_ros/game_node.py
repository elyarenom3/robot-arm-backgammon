"""`game`: the backgammon robot's brain as a ROS node.

It runs the same GameManager, perception, calibration and manipulation code as
`robotgammon rig play`, but reaches the arm, the vacuum and the camera through ROS
(robotgammon_ros.adapters), and tells the rest of the graph what it is doing:

    /robotgammon/events    GameEvent    everything the manager announces (and its questions)
    /robotgammon/board     BoardState   the game as I believe it is (latched, refreshed at state_hz)
    /robotgammon/dice      DiceReading  every look at the dice tray
    /robotgammon/markers   MarkerArray  checkers for RViz
    /tf_static             board -> roarm_base (arm mount), board -> camera_optical (from the markers)

and listens on /robotgammon/human (HumanCommand) for buttons, voice and answers.

Parameters: config (extra YAML over configs/rig.yaml; "" for configs/local.yaml), calib_dir, engine, prior,
length, games, use_cnn, commentary, llm, frame_interval, wait_for_calibration,
image_topic, info_topic, out, exit_when_done, state_hz, speedup (simulation only).
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point, TransformStamped
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from robotgammon_interfaces.msg import BoardState, DiceReading
from sensor_msgs.msg import CameraInfo
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .adapters import RosArmDriver, RosInteraction, RosTable, RosVacuum, _Latest, publish_event
from .convert import (
    MM,
    camera_transform,
    checker_markers,
    image_to_array,
    intrinsics_from_camera_info,
    mount_transform,
)


class GameNode(Node):
    def __init__(self):
        super().__init__("robotgammon_game")
        p = self.declare_parameter
        self.p = {
            "config": p("config", "").value,
            "calib_dir": p("calib_dir", "calibration_data").value,
            "engine": p("engine", "gnubg:3").value,
            "prior": p("prior", "gnubg:0").value,
            "length": int(p("length", 5).value),
            "games": int(p("games", 1).value),
            "use_cnn": bool(p("use_cnn", True).value),
            "commentary": bool(p("commentary", True).value),
            "llm": bool(p("llm", False).value),
            "frame_interval": float(p("frame_interval", 0.0).value),
            "wait_for_calibration": float(p("wait_for_calibration", 0.0).value),
            "image_topic": p("image_topic", "/camera/image_raw").value,
            "info_topic": p("info_topic", "/camera/camera_info").value,
            "out": p("out", "runs/ros").value,
            "exit_when_done": bool(p("exit_when_done", False).value),
            "state_hz": float(p("state_hz", 5.0).value),
            # Simulation only: run the arm this many times faster than the real one.
            "speedup": float(p("speedup", 1.0).value),
            # How far behind its commands the arm can show up in a camera frame.
            "arm_mask_seconds": float(p("arm_mask_seconds", 0.5).value),
        }
        self.io = RosInteraction(self)
        self.driver = RosArmDriver(self)
        self.vacuum = RosVacuum(self, arm=self.driver)
        self.table = RosTable(self, None, None, self.p["image_topic"])
        self._info = _Latest()
        self.create_subscription(CameraInfo, self.p["info_topic"], self._info.put, 2)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.board_pub = self.create_publisher(BoardState, "/robotgammon/board", latched)
        self.dice_pub = self.create_publisher(DiceReading, "/robotgammon/dice", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/robotgammon/markers", latched)
        self.tf = StaticTransformBroadcaster(self)
        self.mgr = None
        self.geom = None
        self._drawn = None
        self._rig = None
        self._log_seen = 0
        self._holds_saved = 0
        self.create_timer(0.5, self._report_holds)
        self.done = threading.Event()
        self.result = 1
        self.create_timer(1.0 / max(0.5, self.p["state_hz"]), self._publish_board)

    # ------------------------------------------------------------------ the game, in its own thread
    def run(self) -> None:
        try:
            self.result = self._play()
        except Exception as e:
            self.get_logger().error(f"game stopped: {e}\n{traceback.format_exc()}")
            publish_event(self, self.io.pub, "say", {"text": f"I have to stop: {e}"})
            self.result = 1
        finally:
            self.done.set()

    def _play(self) -> int:
        from robotgammon.arm.controller import ArmController
        from robotgammon.arm.gravity import GravityModel
        from robotgammon.calibration.camera import Intrinsics
        from robotgammon.calibration.fit import ErrorModel
        from robotgammon.manager.fsm import GameManager, ManagerConfig
        from robotgammon.manip.primitives import Manipulator
        from robotgammon.play.players import EnginePlayer
        from robotgammon.records.log import MatchLog
        from robotgammon.rig.config import RigConfig
        from robotgammon.rig.geometry import BoardGeometry
        from robotgammon.rig.live import LiveRig, attach_camera
        from robotgammon.rig.settings import check_settings

        log = self.get_logger()
        calib = Path(self.p["calib_dir"])
        model = calib / "arm_model.json"
        deadline = time.monotonic() + self.p["wait_for_calibration"]
        while not model.exists() and time.monotonic() < deadline:
            time.sleep(0.5)
        if not model.exists():
            raise RuntimeError(f"no arm calibration at {model}: run `robotgammon rig arm` first")
        # After the wait, because the simulator writes its config along with its calibration.
        cfg = RigConfig.load(override=self.p["config"] or None)
        rep = check_settings(cfg, calib)
        for line in rep.warnings:
            log.warn(line)
        if rep.errors:
            raise RuntimeError("; ".join(rep.errors))
        geom = self.geom = BoardGeometry(cfg)
        self.vacuum.use_config(cfg)
        if not self.driver.wait_until_up(30.0):
            raise RuntimeError("no arm: start roarm_driver (or sim_rig)")
        ctl = ArmController.from_config(cfg, self.driver)
        if self.p["speedup"] != 1.0:
            k = self.p["speedup"]
            lim = ctl.limits
            ctl.limits = type(lim)(lim.v_max * k, lim.a_max * k * k, lim.v_descend * k, lim.rate_hz)
        self.driver.rate_hz = ctl.limits.rate_hz
        ctl.correction = ErrorModel.load(model).correction
        if (calib / "gravity.json").exists():
            ctl.gravity = GravityModel.from_dict(json.loads((calib / "gravity.json").read_text()))
        manip = Manipulator(ctl, self.vacuum, geom)
        self.table.geom, self.table.manip = geom, manip
        if not self.table.wait_until_up(30.0):
            raise RuntimeError(f"no images on {self.p['image_topic']}")
        info = self._info.first(5.0)
        intr = None if info is None else intrinsics_from_camera_info(info.k, info.d, info.width, info.height)
        if intr is None:
            path = calib / "intrinsics.json"
            if not path.exists():
                raise RuntimeError(f"camera_info is uncalibrated and there is no {path}: run `robotgammon rig camera`")
            intr = Intrinsics.load(path)
        rig = LiveRig(cfg, geom, None, self.driver, self.vacuum, ctl, manip, self.table, intr)
        attach_camera(rig, use_cnn=self.p["use_cnn"], mask_seconds=self.p["arm_mask_seconds"])
        self._rig = rig
        log.info(f"board found from {rig.cam.markers_used} markers ({rig.cam.reproj_px:.2f} px)")
        self._static_tf(ctl.mount, rig.cam)
        per = rig.perception
        per.dice = self._dice_reporter(per.dice)

        robot = EnginePlayer(_engine(self.p["engine"], log), name="robot")
        prior = _engine(self.p["prior"], log)
        rc = geom.robot_color
        mlog = MatchLog(length=self.p["length"], white_name="robot" if rc.name == "WHITE" else "human",
                        black_name="human" if rc.name == "WHITE" else "robot")
        mcfg = ManagerConfig(robot_color=rc, frame_interval=self.p["frame_interval"])
        self.mgr = GameManager(self.table, per, robot, self.io, mcfg, prior_engine=prior,
                               listeners=[self._on_event], log=mlog)
        if self.p["commentary"]:
            from robotgammon.ui.commentary import ClaudeCommentary, Commentator

            llm = None
            if self.p["llm"]:
                try:
                    llm = ClaudeCommentary()
                except Exception as e:
                    log.warn(f"commentary without Claude: {e}")
            Commentator(prior, llm=llm).attach(self.mgr)
        if prior is not None:
            from robotgammon.ui.postgame import PostGameReport

            PostGameReport(prior).attach(self.mgr)
        ctl.paused = lambda: self.io.paused
        ctl.pause_timeout = 60.0
        try:
            self.mgr.play_match(self.p["length"], max_games=self.p["games"])
        finally:
            out = Path(self.p["out"])
            out.mkdir(parents=True, exist_ok=True)
            stem = time.strftime("%Y%m%d-%H%M%S")
            if mlog.games:
                mlog.save(out, stem)
            self.mgr.save_run(out, stem)
            try:
                ctl.park()
            except Exception:
                pass
        return 0

    # ------------------------------------------------------------------ when the arm stops
    def _report_holds(self) -> None:
        """Log whenever the arm stops for something in its way, and keep a picture of what
        it saw, so a hold can be explained afterwards (and a false one fixed)."""
        rig = self._rig
        if rig is None:
            return
        log = rig.ctl.log
        new, self._log_seen = log[self._log_seen:], len(log)
        for e in new:
            if e[0] == "pause":
                where = ", ".join(f"({b[0]:.0f}, {b[1]:.0f})" for b in e[2]) or "somewhere I can't say"
                self.get_logger().warn(f"arm held on its way to ({e[1][0]:.0f}, {e[1][1]:.0f}): something at {where}")
                self._save_hold_picture()
            elif e[0] in ("resume", "user pause", "blocked, told to carry on"):
                self.get_logger().info(f"arm: {e[0]}")

    def _save_hold_picture(self, limit: int = 20) -> None:
        import cv2
        import numpy as np

        from robotgammon.rig.live import arm_mask

        rig = self._rig
        m = self.table._img.msg
        hands = rig.perception.hands
        if m is None or hands.background is None or self._holds_saved >= limit:
            return
        img = image_to_array(m.height, m.width, m.encoding, m.step, m.data).copy()
        h, w = img.shape[:2]
        trail = rig.ctl.recent_positions(self.p["arm_mask_seconds"] + getattr(rig.table, "last_age", 0.0))
        mask = arm_mask(rig.cam, (h, w), trail, rig.ctl.mount.base_xy, rig.ctl.mount.shoulder_height)
        img[mask > 0] = (0.6 * img[mask > 0] + 0.4 * np.array([255, 120, 0])).astype(np.uint8)
        for r in hands.last_regions:
            px = rig.cam.project(np.column_stack([r, np.full(len(r), hands.hand_height)]))
            cv2.polylines(img, [px.astype(np.int32)], True, (0, 0, 255), 3)
        bg = cv2.cvtColor(np.clip(hands.background, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)
        bg = cv2.resize(bg, (w, h))
        out = Path(self.p["out"])
        out.mkdir(parents=True, exist_ok=True)
        self._holds_saved += 1
        # now (arm mask tinted blue, what's in the way outlined red) | the reference
        cv2.imwrite(str(out / f"held-{self._holds_saved:02d}.jpg"), np.hstack([img, bg]))

    # ------------------------------------------------------------------ telling the graph
    def _on_event(self, event: str, payload: dict) -> None:
        publish_event(self, self.io.pub, event, payload)
        if "board" in payload:
            self._publish_board()

    def _publish_board(self) -> None:
        from robotgammon.core.snapshot import game_to_dict

        mgr = self.mgr
        if mgr is None or mgr.game is None:
            return
        g, phase = mgr.game, mgr.phase.value
        m = BoardState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "board"
        m.phase = phase
        m.robot_color = mgr.robot_color.name.lower()
        m.turn = "" if g.turn is None else g.turn.name.lower()
        m.white = [int(v) for v in g.white]
        m.black = [int(v) for v in g.black]
        m.dice = [] if g.dice is None else [int(v) for v in g.dice]
        m.cube_value = int(g.cube.value)
        m.cube_owner = "" if g.cube.owner is None else g.cube.owner.name.lower()
        m.match_length = int(g.match.length)
        m.score = [int(v) for v in g.match.score]
        m.game_json = json.dumps(game_to_dict(g, phase))
        self.board_pub.publish(m)
        if (g.white, g.black) != self._drawn:
            self._drawn = (g.white, g.black)
            self._publish_markers(g.white, g.black)

    def _publish_markers(self, white, black) -> None:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        x0, y0, x1, y1 = self.geom.field_bounds()
        board = Marker()
        board.header.frame_id, board.header.stamp = "board", stamp
        board.ns, board.id, board.type, board.action = "board", 0, Marker.CUBE, Marker.ADD
        board.pose.position.x, board.pose.position.y, board.pose.position.z = (x0 + x1) / 2 / MM, (y0 + y1) / 2 / MM, -0.002
        board.pose.orientation.w = 1.0
        board.scale.x, board.scale.y, board.scale.z = (x1 - x0) / MM, (y1 - y0) / MM, 0.004
        board.color.r, board.color.g, board.color.b, board.color.a = 0.1, 0.45, 0.2, 1.0
        arr.markers.append(board)
        for i, c in enumerate(checker_markers(self.geom, white, black)):
            m = Marker()
            m.header.frame_id, m.header.stamp = "board", stamp
            m.ns, m.id, m.type, m.action = "checkers", i, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = c["xyz"]
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = self.geom.cd / MM
            m.scale.z = self.geom.ct / MM
            shade = 0.92 if c["color"] == "white" else 0.12
            m.color.r = m.color.g = m.color.b = shade
            m.color.a = 1.0
            arr.markers.append(m)
        self.marker_pub.publish(arr)

    def _dice_reporter(self, read):
        def dice(img):
            r = read(img)
            m = DiceReading()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "board"
            m.values = [int(d.value) for d in r.dice]
            m.cocked = [bool(d.cocked) for d in r.dice]
            m.confidence = [float(d.confidence) for d in r.dice]
            top = float(self.geom.fixtures["die_size"]) / MM
            m.positions = [Point(x=d.xy[0] / MM, y=d.xy[1] / MM, z=top) for d in r.dice]
            self.dice_pub.publish(m)
            return r

        return dice

    def _static_tf(self, mount, cam) -> None:
        out = []
        for child, (t, q) in (("roarm_base", mount_transform(mount)), ("camera_optical", camera_transform(cam))):
            ts = TransformStamped()
            ts.header.stamp = self.get_clock().now().to_msg()
            ts.header.frame_id = "board"
            ts.child_frame_id = child
            ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = t
            (ts.transform.rotation.x, ts.transform.rotation.y,
             ts.transform.rotation.z, ts.transform.rotation.w) = q
            out.append(ts)
        self.tf.sendTransform(out)


def _engine(spec: str, log):
    from robotgammon.engine import make_engine

    try:
        return make_engine(spec)
    except Exception as e:
        log.warn(f"{spec} unavailable ({e}); using the heuristic engine")
        return make_engine("heuristic")


def main(args=None):
    rclpy.init(args=args)
    node = GameNode()
    # One thread is plenty: every callback just stores a message or publishes one, and
    # the game's blocking waits happen on its own thread. I had a four-thread executor
    # here, and with all the callbacks in the node's default (mutually exclusive) group
    # it spun flat out rebuilding its wait set whenever a callback was queued, which
    # took the CPU, and the GIL, away from the game thread and slowed the arm down.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    worker = threading.Thread(target=node.run, name="game", daemon=True)
    worker.start()
    code = 0
    try:
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.2)
            if node.done.is_set() and node.p["exit_when_done"]:
                code = node.result
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)
