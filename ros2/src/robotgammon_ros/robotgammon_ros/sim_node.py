"""`sim_rig`: the whole table in one node, standing in for the real hardware.

It offers exactly what `roarm_driver` and a camera driver offer (/roarm/*, /vacuum/*,
/joint_states, /camera/image_raw, /camera/camera_info), backed by the simulator:
the simulated arm with its sag and friction, the physical world, and rendered
camera frames. It also plays the human: a simulated opponent who follows the game
from /robotgammon/board and /robotgammon/events, rolls, moves checkers by hand,
answers questions and presses buttons over /robotgammon/human.

So the `game` node runs here exactly as it does on the real rig.

Parameters:
    seed            world and opponent randomness (0)
    fps             camera frame rate (8)
    calib_dir       where I write what the game node loads: the arm calibration, the sag, and
                    rig.yaml with the board's height as I found it by touching it
    human_engine    how the simulated human plays (heuristic)
    pause_prob      how often the human stops halfway through a move (0.3)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile
from robotgammon_interfaces.msg import BoardState, GameEvent
from sensor_msgs.msg import CameraInfo, Image

from robotgammon.core.snapshot import game_from_dict
from robotgammon.manager.fsm import Phase
from robotgammon.manager.interaction import HumanEvent

from .adapters import CommandPublisher
from .convert import array_to_image_fields, camera_info_fields
from .driver_node import ArmNode


class SimRigNode(ArmNode):
    def __init__(self):
        super().__init__("sim_rig")
        from robotgammon.core.position import INITIAL_SIDE
        from robotgammon.engine import make_engine
        from robotgammon.perception.render import Renderer
        from robotgammon.play.players import EnginePlayer
        from robotgammon.sim.human import SimHuman
        from robotgammon.sim.rig import build_sim_rig

        seed = int(self.declare_parameter("seed", 0).value)
        fps = float(self.declare_parameter("fps", 8.0).value)
        calib_dir = Path(self.declare_parameter("calib_dir", "/tmp/robotgammon_sim").value)
        human_engine = self.declare_parameter("human_engine", "heuristic").value
        pause_prob = float(self.declare_parameter("pause_prob", 0.3).value)

        self.get_logger().info("building and calibrating the simulated rig...")
        calib_dir.mkdir(parents=True, exist_ok=True)
        (calib_dir / "arm_model.json").unlink(missing_ok=True)  # the last run's isn't this arm's
        self.rig = build_sim_rig(seed=seed)
        (calib_dir / "gravity.json").write_text(json.dumps(self.rig.ctl.gravity.to_dict()))
        height = round(float(self.rig.ctl.mount.shoulder_height), 3)
        (calib_dir / "rig.yaml").write_text(f"arm_mount:\n  shoulder_height: {height}\n")
        self.rig.model.save(calib_dir / "arm_model.json")  # last: the game waits for this one
        geom, world = self.rig.geom, self.rig.world
        world.set_position(INITIAL_SIDE, INITIAL_SIDE, sloppiness=1.0)
        world.set_dice([3, 5])
        world.hands = []
        self.rig.ctl.park()

        self.renderer = Renderer(geom)
        self.rng = np.random.default_rng(seed)
        self.img_pub = self.create_publisher(Image, "/camera/image_raw", 2)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", 2)
        self.info = camera_info_fields(self.renderer.cam.intr)

        # The opponent follows the game through a mirror of the manager.
        self.mirror = SimpleNamespace(game=None, phase=None, listeners=[], turn_key=None)
        self.commands = CommandPublisher(self)
        player = EnginePlayer(make_engine(human_engine), name="human")
        self.human = SimHuman(world, geom, player, geom.robot_color.other, self.commands, seed=seed + 7,
                              pause_prob=pause_prob)
        self.human.manager = self.mirror
        q = QoSProfile(depth=50)
        self.create_subscription(BoardState, "/robotgammon/board", self._on_board, q)
        self.create_subscription(GameEvent, "/robotgammon/events", self._on_event, q)

        self.serve_arm(self.rig.arm, world.vacuum, feedback_hz=15.0)
        self.create_timer(1.0 / fps, self._frame)
        self.get_logger().info(f"simulated rig up: camera at {fps:g} fps, calibration in {calib_dir}")

    def _on_board(self, m: BoardState) -> None:
        if m.game_json:
            d = json.loads(m.game_json)
            self.mirror.game = game_from_dict(d)
            self.mirror.turn_key = (d["match"]["games_played"], d.get("moves", 0))
        try:
            self.mirror.phase = Phase(m.phase)
        except ValueError:
            pass

    def _on_event(self, m: GameEvent) -> None:
        payload = json.loads(m.json) if m.json else {}
        self.human.on_event(m.event, payload)
        if m.event == "ask":
            ans = self.human.answer(payload.get("text", ""), payload.get("options", []))
            if ans is not None:
                self.commands.push(HumanEvent("answer", {"value": ans}))

    def _frame(self) -> None:
        try:
            self.human.step()
        except Exception as e:  # a confused opponent shouldn't take the camera down with it
            self.get_logger().error(f"simulated human: {e}", throttle_duration_sec=2.0)
        img = self.renderer.render(self.rig.world.snapshot(), rng=self.rng)
        if not rclpy.ok():
            return  # shut down while I was rendering: nobody left to send it to
        stamp = self.get_clock().now().to_msg()
        msg = Image(**array_to_image_fields(img))
        msg.header.stamp = stamp
        msg.header.frame_id = "camera_optical"
        self.img_pub.publish(msg)
        info = CameraInfo(**self.info)
        info.header = msg.header
        self.info_pub.publish(info)


def main(args=None):
    rclpy.init(args=args)
    node = SimRigNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # A frame can still be on its way out when the launch shuts down, and then the
        # publish fails. That's shutdown, not a fault; anything while running is.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
