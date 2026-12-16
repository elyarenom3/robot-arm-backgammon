"""`roarm_driver`: the RoArm-M3 and the suction cup as a ROS node.

It does no planning and knows nothing about backgammon: tool-pose commands in,
feedback and joint states out, plus hold/torque/home and the vacuum. All the clever
parts (calibration, motion profiles, the game) live in the `game` node, which talks
to this one through robotgammon_ros.adapters.

Parameters:
    arm       auto | serial:/dev/ttyUSB0 | wifi:192.168.4.1 | sim
    vacuum    arm | relay:/dev/ttyUSB1 | serial:/dev/ttyUSB1 | sim
    config    extra YAML over configs/rig.yaml ("": configs/local.yaml, if there is one)
    feedback_hz   how often I ask the arm where it is (T:105), default 15
"""

from __future__ import annotations

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from robotgammon_interfaces.msg import ArmFeedback, ToolPose
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32
from std_srvs.srv import SetBool, Trigger

from .convert import JOINT_NAMES, MM


class ArmNode(Node):
    """Shared by the real driver and the simulator: subclasses connect a robotgammon
    ArmDriver and Vacuum, then call serve_arm()."""

    driver = None
    vacuum = None
    applied_seq = 0

    def serve_arm(self, driver, vacuum, feedback_hz: float = 15.0) -> None:
        self.driver = driver
        self.vacuum = vacuum
        self.create_subscription(ToolPose, "/roarm/cmd", self._on_cmd, 50)
        self.fb_pub = self.create_publisher(ArmFeedback, "/roarm/feedback", 10)
        self.js_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.p_pub = self.create_publisher(Float32, "/vacuum/pressure", 10)
        self.create_service(Trigger, "/roarm/hold", self._on_hold)
        self.create_service(SetBool, "/roarm/torque", self._on_torque)
        self.create_service(Trigger, "/roarm/home", self._on_home)
        self.create_service(SetBool, "/vacuum/set", self._on_vacuum)
        self.create_timer(1.0 / feedback_hz, self._tick)
        # Answer sync waits quickly too, not only at the feedback rate.
        self.create_timer(0.02, self._tick_if_behind)
        self._reported_seq = 0
        self.errors = 0

    # ------------------------------------------------------------------ commands
    def _on_cmd(self, m: ToolPose) -> None:
        g = None if math.isnan(m.gripper) else m.gripper
        try:
            self.driver.move_to(m.x * MM, m.y * MM, m.z * MM, m.pitch, m.roll, g)
        except Exception as e:  # out of reach, serial hiccup: say so, keep going
            self.errors += 1
            self.get_logger().error(f"move_to failed: {e}")
        self.applied_seq = m.seq

    def _on_hold(self, _req, res):
        self.driver.hold()
        res.success = True
        return res

    def _on_torque(self, req, res):
        # Off takes a while: the arm folds itself up first, and I answer once it has.
        self.driver.torque(bool(req.data))
        res.success = True
        return res

    def _on_home(self, _req, res):
        self.driver.home()
        res.success = True
        return res

    def _on_vacuum(self, req, res):
        if req.data:
            self.vacuum.grip()
        else:
            self.vacuum.release()
        held = self.vacuum.holding() if req.data else False
        res.success = bool(held)
        res.message = "unknown" if held is None else ("sealed" if held else "open")
        return res

    # ------------------------------------------------------------------ state out
    def _tick_if_behind(self) -> None:
        if self.applied_seq != self._reported_seq:
            self._tick()

    def _tick(self) -> None:
        try:
            fb = self.driver.feedback()
        except Exception as e:
            self.get_logger().warn(f"no feedback: {e}", throttle_duration_sec=5.0)
            return
        now = self.get_clock().now().to_msg()
        m = ArmFeedback()
        m.header.stamp = now
        m.header.frame_id = "roarm_base"
        m.tool.header = m.header
        m.tool.x, m.tool.y, m.tool.z = fb.x / MM, fb.y / MM, fb.z / MM
        m.tool.pitch = float(fb.pitch)
        m.tool.roll = float(fb.joints[4])
        m.tool.gripper = float(fb.joints[5])
        m.joints = [float(v) for v in fb.joints]
        m.loads = [float(v) for v in fb.loads]
        m.voltage = float(fb.voltage)
        m.applied_seq = self.applied_seq
        self._reported_seq = self.applied_seq
        self.fb_pub.publish(m)
        js = JointState()
        js.header.stamp = now
        js.name = list(JOINT_NAMES)
        js.position = [float(v) for v in fb.joints]
        self.js_pub.publish(js)
        p = self.vacuum.pressure() if self.vacuum.has_sensor else None
        self.p_pub.publish(Float32(data=float("nan") if p is None else float(p)))


class DriverNode(ArmNode):
    def __init__(self):
        from robotgammon.rig.config import RigConfig
        from robotgammon.rig.live import connect_arm, connect_vacuum

        super().__init__("roarm_driver")
        arm = self.declare_parameter("arm", "auto").value
        vac = self.declare_parameter("vacuum", "arm").value
        cfg = RigConfig.load(override=self.declare_parameter("config", "").value or None)
        hz = float(self.declare_parameter("feedback_hz", 15.0).value)
        self.transport, driver = connect_arm(arm, cfg)
        driver.gripper = float(cfg["tool"]["gripper_hold"])  # where the jaw stays while the cup works
        self.serve_arm(driver, connect_vacuum(vac, self.transport, cfg), hz)
        self.get_logger().info(f"arm on {arm}, vacuum on {vac}")

    def close(self) -> None:
        for thing in (self.vacuum, self.driver):
            try:
                thing.close()
            except Exception:
                pass


def main(args=None):
    from robotgammon.rig.config import RigSetupError

    rclpy.init(args=args)
    node, code = None, 0
    try:
        node = DriverNode()
        rclpy.spin(node)
    except RigSetupError as e:  # no arm on that port, or settings that can't be right
        print(f"roarm_driver: {e}", flush=True)
        code = 1
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.vacuum.release()
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)
