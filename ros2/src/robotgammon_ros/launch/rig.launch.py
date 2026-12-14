"""The real robot: RoArm-M3 + suction cup + overhead USB camera.

    ros2 launch robotgammon_ros rig.launch.py arm:=serial:/dev/ttyUSB0 \
        camera_info_url:=file:///path/to/calibration_data/camera_info.yaml

Calibrate first with the plain CLI (robotgammon rig camera, robotgammon rig arm),
then `ros2 run robotgammon_ros camera_info_from_intrinsics` to hand the camera
calibration to the camera driver. The camera driver is v4l2_camera here; any driver
that publishes /camera/image_raw and /camera/camera_info will do (usb_cam, a
GStreamer pipeline, ...).
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("robotgammon_ros"))
    urdf = (share / "urdf" / "roarm_m3.urdf").read_text()
    a = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="serial:/dev/ttyUSB0"),
        DeclareLaunchArgument("vacuum", default_value="arm"),
        DeclareLaunchArgument("video_device", default_value="/dev/video0"),
        DeclareLaunchArgument("camera_info_url", default_value=""),
        DeclareLaunchArgument("calib_dir", default_value="calibration_data"),
        DeclareLaunchArgument("config", default_value="configs/local.yaml"),
        DeclareLaunchArgument("engine", default_value="gnubg:3"),
        DeclareLaunchArgument("length", default_value="5"),
        DeclareLaunchArgument("llm", default_value="false"),
        DeclareLaunchArgument("tts", default_value="auto"),
        DeclareLaunchArgument("voice_model", default_value=""),
        DeclareLaunchArgument("camera", default_value="true", description="start v4l2_camera here"),
        DeclareLaunchArgument("rviz", default_value="false"),
        Node(package="robotgammon_ros", executable="roarm_driver", name="roarm_driver", output="screen",
             parameters=[{"arm": a("arm"), "vacuum": a("vacuum")}]),
        Node(package="v4l2_camera", executable="v4l2_camera_node", name="overhead_camera", output="screen",
             condition=IfCondition(a("camera")),
             parameters=[{"video_device": a("video_device"), "image_size": [1920, 1080],
                          "camera_info_url": a("camera_info_url")}],
             remappings=[("image_raw", "/camera/image_raw"), ("camera_info", "/camera/camera_info")]),
        Node(package="robotgammon_ros", executable="game", name="robotgammon_game", output="screen",
             parameters=[{"calib_dir": a("calib_dir"), "config": a("config"), "engine": a("engine"),
                          "length": a("length"), "llm": a("llm"), "frame_interval": 0.0}]),
        Node(package="robotgammon_ros", executable="side_screen", name="side_screen", output="screen"),
        Node(package="robotgammon_ros", executable="voice", name="voice", output="screen",
             parameters=[{"tts": a("tts"), "voice_model": a("voice_model")}]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="rviz2", executable="rviz2", name="rviz2", condition=IfCondition(a("rviz")),
             arguments=["-d", str(share / "config" / "robotgammon.rviz")]),
    ])
