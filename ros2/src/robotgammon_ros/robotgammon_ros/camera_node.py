"""`overhead_camera`: my USB camera (or phone) as a ROS camera.

It opens the camera the way the rest of my code does: compressed pictures before the
size, exposure and focus pinned if the camera allows it, and a complaint if it sends a
different size from the one the lens was measured at. That last one matters. A lens
calibration for the wrong size puts everything a few millimetres out without saying so.

Publishes /camera/image_raw and /camera/camera_info. Any other driver that publishes
those two will do as well.

Parameters:
    config      extra YAML over configs/rig.yaml ("": configs/local.yaml, if there is one)
    calib_dir   where the measured lens is (intrinsics.json)
    device      camera number, path or address ("": cameras.overhead.device)
    fps         how often I publish (8). A 5 MP picture is 15 MB on a topic, so no more
                often than the game needs
"""

from __future__ import annotations

import threading
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from .convert import array_to_image_fields, camera_info_fields


class CameraNode(Node):
    def __init__(self):
        from robotgammon.calibration.camera import Intrinsics
        from robotgammon.rig.camera import CameraError, camera_settings, need_size, open_camera
        from robotgammon.rig.config import RigConfig

        super().__init__("overhead_camera")
        cfg = RigConfig.load(override=self.declare_parameter("config", "").value or None)
        path = Path(self.declare_parameter("calib_dir", "calibration_data").value) / "intrinsics.json"
        device = self.declare_parameter("device", "").value
        fps = float(self.declare_parameter("fps", 8.0).value)
        want = camera_settings(cfg, device if device != "" else None)
        self.cap = open_camera(**want)
        ok, img = self.cap.read()
        if not ok:
            raise CameraError(f"camera {want['device']} opened but doesn't send a picture")
        self.info = None
        if path.exists():
            intr = Intrinsics.load(path)
            need_size(img, intr.size)
            self.info = camera_info_fields(intr)
        else:
            self.get_logger().warn(f"the lens isn't measured yet (no {path}): run `robotgammon rig camera --capture 20`")
        self.img_pub = self.create_publisher(Image, "/camera/image_raw", qos_profile_sensor_data)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", 2)
        self._newest, self._lock, self._running = None, threading.Lock(), True
        self._misses = 0
        # I read every frame as it comes, so that what I publish is never an old one that
        # was waiting in the camera's buffer.
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.create_timer(1.0 / fps, self._publish)
        self.get_logger().info(f"camera {want['device']}: {img.shape[1]} x {img.shape[0]}, publishing at {fps:g} a second")

    def _read(self) -> None:
        while self._running:
            ok, img = self.cap.read()
            if not ok:
                self._misses += 1
                threading.Event().wait(0.05)
                continue
            with self._lock:
                self._newest = (self.get_clock().now().to_msg(), img)

    def _publish(self) -> None:
        with self._lock:
            got, self._newest = self._newest, None
        if got is None:
            if self._misses > 20:
                self.get_logger().error("the camera has stopped sending pictures", throttle_duration_sec=5.0)
            return
        self._misses = 0
        stamp, img = got
        msg = Image(**array_to_image_fields(img))
        msg.header.stamp = stamp
        msg.header.frame_id = "camera_optical"
        self.img_pub.publish(msg)
        if self.info is not None:
            info = CameraInfo(**self.info)
            info.header = msg.header
            self.info_pub.publish(info)

    def close(self) -> None:
        self._running = False
        self._reader.join(timeout=1.0)
        self.cap.release()


def main(args=None):
    from robotgammon.rig.config import RigSetupError

    rclpy.init(args=args)
    node = None
    code = 0
    try:
        node = CameraNode()
        rclpy.spin(node)
    except RigSetupError as e:
        print(f"overhead_camera: {e}", flush=True)
        code = 1
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)
