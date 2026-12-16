"""The robotgammon interfaces (ArmDriver, Vacuum, Table, Interaction) implemented over
ROS topics and services, so the game manager, calibration and manipulation code run
unchanged whether the arm is on the end of a USB cable or on the end of a ROS graph.

The game logic runs in its own thread and makes blocking calls; an executor spins
the node in another. Every blocking wait here is on a threading primitive that a
callback fills, never on rclpy.spin_until_future_complete.
"""

from __future__ import annotations

import json
import math
import threading
import time

from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from robotgammon_interfaces.msg import ArmFeedback, GameEvent, HumanCommand, ToolPose
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from std_srvs.srv import SetBool, Trigger

from robotgammon.arm.driver import ArmDriver
from robotgammon.arm.protocol import Feedback
from robotgammon.arm.vacuum import Vacuum
from robotgammon.manager.interaction import HumanEvent, QueueInteraction
from robotgammon.manager.table import Table

from .convert import MM, image_to_array, jsonable


class RosUnavailable(RuntimeError):
    pass


def call(client, request, timeout: float = 5.0):
    """Call a service from a thread that is not spinning the node."""
    if not client.wait_for_service(timeout_sec=timeout):
        raise RosUnavailable(f"service {client.srv_name} is not there")
    done = threading.Event()
    future = client.call_async(request)
    future.add_done_callback(lambda _f: done.set())
    if not done.wait(timeout):
        raise RosUnavailable(f"service {client.srv_name} did not answer within {timeout} s")
    return future.result()


class _Latest:
    """The newest message on a topic, and a way to wait for one newer than now."""

    def __init__(self):
        self.msg = None
        self.seq = 0
        self.t = 0.0  # when the newest one arrived
        self.cv = threading.Condition()

    def put(self, msg) -> None:
        with self.cv:
            self.msg = msg
            self.seq += 1
            self.t = time.monotonic()
            self.cv.notify_all()

    def fresh(self, timeout: float):
        """A message that arrived after this call, or the newest one if none does in time."""
        with self.cv:
            seen = self.seq
            self.cv.wait_for(lambda: self.seq > seen, timeout)
            return self.msg

    def first(self, timeout: float):
        with self.cv:
            self.cv.wait_for(lambda: self.msg is not None, timeout)
            return self.msg


# ---------------------------------------------------------------------- arm
class RosArmDriver(ArmDriver):
    """An ArmDriver whose arm is a `roarm_driver` (or `sim_rig`) node."""

    def __init__(self, node: Node, ns: str = "/roarm", rate_hz: float = 30.0):
        self.node = node
        # The controller streams setpoints for a trajectory sampled at rate_hz, and I
        # send them at that rate, like the USB driver does. Unpaced, a whole move lands
        # on the topic at once and the arm jumps to its end.
        self.rate_hz = rate_hz
        self._last_send = 0.0
        self.pub = node.create_publisher(ToolPose, f"{ns}/cmd", 10)
        self._fb = _Latest()
        node.create_subscription(ArmFeedback, f"{ns}/feedback", self._fb.put, 10)
        self.seq = 0
        self._hold = node.create_client(Trigger, f"{ns}/hold")
        self._torque = node.create_client(SetBool, f"{ns}/torque")
        self._home = node.create_client(Trigger, f"{ns}/home")

    def wait_until_up(self, timeout: float = 30.0) -> bool:
        return self._fb.first(timeout) is not None

    def move_to(self, x, y, z, pitch, roll=0.0, gripper=None) -> None:
        m = ToolPose()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.header.frame_id = "roarm_base"
        m.x, m.y, m.z = x / MM, y / MM, z / MM
        m.pitch, m.roll = float(pitch), float(roll)
        if gripper is not None:
            self.gripper = float(gripper)
        m.gripper = float(self.gripper)
        self.seq += 1
        m.seq = self.seq
        dt = 1.0 / self.rate_hz - (time.monotonic() - self._last_send)
        if dt > 0:
            time.sleep(dt)
        self.pub.publish(m)
        self._last_send = time.monotonic()

    def sync(self, timeout: float = 2.0) -> bool:
        """Wait until the driver has applied every command I've sent. Commands go on a
        topic and the vacuum is a service, and nothing orders the two: without this
        the cup could switch on before the last few setpoints of a descent arrive."""
        fb = self._fb
        with fb.cv:
            return fb.cv.wait_for(lambda: fb.msg is not None and fb.msg.applied_seq >= self.seq, timeout)

    def feedback(self) -> Feedback:
        self.sync()
        msg = self._fb.fresh(0.5)
        if msg is None:
            raise RosUnavailable("no feedback from the arm (is roarm_driver running?)")
        t = msg.tool
        return Feedback(t.x * MM, t.y * MM, t.z * MM, t.pitch, tuple(msg.joints), tuple(msg.loads), msg.voltage)

    def hold(self) -> None:
        self.sync()  # or setpoints still queued would carry on after the hold
        call(self._hold, Trigger.Request())

    def torque(self, on: bool) -> None:
        # The arm folds itself up before it lets go, and the driver answers after that.
        call(self._torque, SetBool.Request(data=bool(on)), timeout=40.0)

    def home(self) -> None:
        call(self._home, Trigger.Request())

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)


# ---------------------------------------------------------------------- vacuum
class RosVacuum(Vacuum):
    """vacuum/set (SetBool: on/off, answers whether the cup sealed) and
    vacuum/pressure (Float32 kPa gauge, NaN when there is no sensor). Without a sensor the
    cup gets fixed times to grip and let go, from the config (use_config)."""

    def __init__(self, node: Node, ns: str = "/vacuum", arm: RosArmDriver | None = None):
        self.arm = arm
        self._set = node.create_client(SetBool, f"{ns}/set")
        self._p = _Latest()
        node.create_subscription(Float32, f"{ns}/pressure", self._p.put, 10)
        self._sealed_hint: bool | None = None

    def use_config(self, cfg) -> None:
        v = cfg.get("vacuum") or {}
        self.grip_wait, self.release_wait = float(v.get("grip_wait", 0.3)), float(v.get("release_wait", 0.25))

    @property
    def has_sensor(self) -> bool:  # type: ignore[override]
        m = self._p.msg
        return m is not None and not math.isnan(m.data)

    def grip(self) -> None:
        if self.arm is not None:
            self.arm.sync()
        r = call(self._set, SetBool.Request(data=True))
        self._sealed_hint = bool(r.success) if r.message != "unknown" else None

    def release(self) -> None:
        if self.arm is not None:
            self.arm.sync()
        call(self._set, SetBool.Request(data=False))
        self._sealed_hint = None

    def pressure(self) -> float | None:
        m = self._p.fresh(0.15)
        return None if m is None or math.isnan(m.data) else float(m.data)

    def wait_for_seal(self, timeout: float = 0.6, poll: float = 0.03) -> bool | None:
        if self._sealed_hint:
            return True
        return super().wait_for_seal(timeout, poll)


# ---------------------------------------------------------------------- camera + manipulator
class RosTable(Table):
    """A Table whose camera is a sensor_msgs/Image topic. capture() returns a frame
    that arrived after it was asked for, so nothing the arm just did is missed."""

    def __init__(self, node: Node, geom, manip, image_topic: str = "/camera/image_raw", timeout: float = 3.0):
        self.geom = geom
        self.manip = manip
        self.timeout = timeout
        self._img = _Latest()
        node.create_subscription(Image, image_topic, self._img.put, qos_profile_sensor_data)

    def wait_until_up(self, timeout: float = 30.0) -> bool:
        return self._img.first(timeout) is not None

    def capture(self):
        m = self._img.fresh(self.timeout)
        if m is None:
            return None
        return image_to_array(m.height, m.width, m.encoding, m.step, m.data)

    def latest(self, max_age: float = 0.3):
        """The newest image without waiting for the next, unless the topic has gone quiet."""
        with self._img.cv:
            m, t = self._img.msg, self._img.t
        age = time.monotonic() - t
        if m is None or age > max_age:
            self.last_age = 0.0
            return self.capture()
        self.last_age = age
        return image_to_array(m.height, m.width, m.encoding, m.step, m.data)


# ---------------------------------------------------------------------- people
class RosInteraction(QueueInteraction):
    """Questions go out as GameEvents ("ask"); answers and button presses come back
    as HumanCommands from the side screen, the voice node or anything else."""

    def __init__(self, node: Node, events_topic: str = "/robotgammon/events",
                 human_topic: str = "/robotgammon/human"):
        super().__init__()
        self.node = node
        self.pub = node.create_publisher(GameEvent, events_topic, QoSProfile(depth=50))
        node.create_subscription(HumanCommand, human_topic, self._on_command, QoSProfile(depth=50))
        self.sink = self._ask_out

    def _ask_out(self, event: str, payload: dict) -> None:
        # Spoken lines reach the topic through the manager's own events; questions
        # only come this way.
        if event == "ask":
            publish_event(self.node, self.pub, event, payload)

    def _on_command(self, msg: HumanCommand) -> None:
        try:
            data = json.loads(msg.json) if msg.json else {}
        except ValueError:
            data = {}
        self.push(HumanEvent(msg.kind, data))


class CommandPublisher:
    """What the side screen and voice listener call `interaction`: push() publishes."""

    def __init__(self, node: Node, human_topic: str = "/robotgammon/human"):
        self.node = node
        self.pub = node.create_publisher(HumanCommand, human_topic, QoSProfile(depth=50))
        self.paused = False

    def push(self, event: HumanEvent) -> None:
        m = HumanCommand()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.kind = event.kind
        m.json = json.dumps(event.data or {}, default=jsonable)
        self.pub.publish(m)


def publish_event(node: Node, pub, event: str, payload: dict) -> None:
    m = GameEvent()
    m.header.stamp = node.get_clock().now().to_msg()
    m.header.frame_id = "board"
    m.event = event
    m.json = json.dumps(payload, default=jsonable)
    pub.publish(m)
