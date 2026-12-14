"""`side_screen`: the web page next to the board, as its own node. It draws what
/robotgammon/events and /robotgammon/board say and turns button presses into
/robotgammon/human commands, so it can run on any machine on the network.

Parameters: host (0.0.0.0), port (8765).
"""

from __future__ import annotations

import json

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from robotgammon_interfaces.msg import BoardState, GameEvent

from .adapters import CommandPublisher


class ScreenNode(Node):
    def __init__(self):
        super().__init__("side_screen")
        from robotgammon.ui.server import SideScreen

        host = self.declare_parameter("host", "0.0.0.0").value
        port = int(self.declare_parameter("port", 8765).value)
        self.ui = SideScreen(CommandPublisher(self), host=host, port=port).start()
        self.create_subscription(GameEvent, "/robotgammon/events", self._on_event, QoSProfile(depth=50))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(BoardState, "/robotgammon/board", self._on_board, latched)
        self._last = None
        self.get_logger().info(f"side screen on port {self.ui.port}")

    def _on_event(self, m: GameEvent) -> None:
        self.ui.publish(m.event, json.loads(m.json) if m.json else {})

    def _on_board(self, m: BoardState) -> None:
        # Keeps a page opened mid-game in step without waiting for the next move.
        state = {
            "board": {"white": list(m.white), "black": list(m.black)},
            "score": {"white": int(m.score[0]), "black": int(m.score[1])},
            "cube": {"value": int(m.cube_value), "owner": m.cube_owner or None},
            "phase": m.phase, "robot": m.robot_color,
        }
        if state != self._last:
            self._last = state
            self.ui.publish("state", state)


def main(args=None):
    rclpy.init(args=args)
    node = ScreenNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.ui.stop()
        node.destroy_node()
        rclpy.try_shutdown()
