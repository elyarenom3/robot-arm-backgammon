"""`monitor`: follow a game from a terminal. Prints what the robot says and does, one
line per event, and (with exit_after_game) exits 0 when a game ends, which is what
the simulated end-to-end test waits for.
"""

from __future__ import annotations

import json
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from robotgammon_interfaces.msg import GameEvent


class MonitorNode(Node):
    def __init__(self):
        super().__init__("robotgammon_monitor")
        self.exit_after_game = bool(self.declare_parameter("exit_after_game", False).value)
        self.counts: dict[str, int] = {}
        self.finished = False
        self.t0 = time.monotonic()
        self.create_subscription(GameEvent, "/robotgammon/events", self._on_event, QoSProfile(depth=100))

    def _on_event(self, m: GameEvent) -> None:
        p = json.loads(m.json) if m.json else {}
        key = f"{m.event}:{p.get('by', '')}" if m.event == "move" else m.event
        self.counts[key] = self.counts.get(key, 0) + 1
        t = time.monotonic() - self.t0
        if m.event in ("say", "ask", "help", "comment"):
            print(f"[{t:6.1f}] {m.event:8s} {p.get('text', '')}", flush=True)
        elif m.event == "move":
            print(f"[{t:6.1f}] move     {p.get('by')}: {p.get('play') or p.get('text', '')}", flush=True)
        elif m.event in ("game_over", "match_over"):
            print(f"[{t:6.1f}] {m.event} {json.dumps(p.get('score'))} counts={self.counts}", flush=True)
            if self.exit_after_game:
                self.finished = True


def main(args=None):
    rclpy.init(args=args)
    node = MonitorNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
