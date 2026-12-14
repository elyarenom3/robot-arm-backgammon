"""`voice`: the robot's voice and ears as a node. It speaks what the game says and
asks (/robotgammon/events) and, given a vosk model, turns the few words it listens
for into /robotgammon/human commands.

Parameters: tts (auto, say, espeak-ng, espeak, pyttsx3, print), voice_model ('' = don't listen).
"""

from __future__ import annotations

import json

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from robotgammon_interfaces.msg import GameEvent

from .adapters import CommandPublisher


class VoiceNode(Node):
    def __init__(self):
        super().__init__("voice")
        from robotgammon.ui.speech import Speaker, VoiceListener

        self.speaker = Speaker(self.declare_parameter("tts", "auto").value)
        model = self.declare_parameter("voice_model", "").value
        self.listener = VoiceListener(CommandPublisher(self), model).start() if model else None
        self.create_subscription(GameEvent, "/robotgammon/events", self._on_event, QoSProfile(depth=50))
        self.get_logger().info(f"speaking with {self.speaker.backend}, {'listening' if self.listener else 'not listening'}")

    def _on_event(self, m: GameEvent) -> None:
        self.speaker.listener(m.event, json.loads(m.json) if m.json else {})


def main(args=None):
    rclpy.init(args=args)
    node = VoiceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.listener:
            node.listener.stop()
        node.speaker.close()
        node.destroy_node()
        rclpy.try_shutdown()
