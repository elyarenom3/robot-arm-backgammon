"""The real robot: RoArm-M3 + suction cup + overhead camera.

    ros2 launch robotgammon_ros rig.launch.py
    ros2 launch robotgammon_ros rig.launch.py arm:=serial:/dev/ttyUSB0 vacuum:=relay:/dev/ttyUSB1

Calibrate first with the plain CLI (robotgammon rig camera, robotgammon rig arm), from
the same folder, so that calib_dir points at the result. Everything else (which camera,
the picture size, the suction's timing, where the cup is) comes from configs/local.yaml.
To use another camera driver, camera:=false and have it publish /camera/image_raw and
/camera/camera_info.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("robotgammon_ros"))
    urdf = (share / "urdf" / "roarm_m3.urdf").read_text()
    a = LaunchConfiguration

    def text(name):  # left alone, an empty string or a bare 1 doesn't arrive as text
        return ParameterValue(a(name), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="auto"),
        DeclareLaunchArgument("vacuum", default_value="arm", description="arm, relay:PORT or serial:PORT"),
        DeclareLaunchArgument("device", default_value="", description="which camera, if not the config's"),
        DeclareLaunchArgument("fps", default_value="8.0", description="camera pictures a second"),
        DeclareLaunchArgument("calib_dir", default_value="calibration_data"),
        DeclareLaunchArgument("config", default_value="", description="settings file, if not configs/local.yaml"),
        DeclareLaunchArgument("engine", default_value="gnubg:3"),
        DeclareLaunchArgument("length", default_value="5"),
        DeclareLaunchArgument("llm", default_value="false"),
        DeclareLaunchArgument("tts", default_value="auto"),
        DeclareLaunchArgument("voice_model", default_value=""),
        DeclareLaunchArgument("camera", default_value="true", description="start my camera node here"),
        DeclareLaunchArgument("rviz", default_value="false"),
        Node(package="robotgammon_ros", executable="roarm_driver", name="roarm_driver", output="screen",
             parameters=[{"arm": a("arm"), "vacuum": a("vacuum"), "config": text("config")}]),
        Node(package="robotgammon_ros", executable="overhead_camera", name="overhead_camera", output="screen",
             condition=IfCondition(a("camera")),
             parameters=[{"device": text("device"), "fps": a("fps"), "config": text("config"), "calib_dir": a("calib_dir")}]),
        Node(package="robotgammon_ros", executable="game", name="robotgammon_game", output="screen",
             parameters=[{"calib_dir": a("calib_dir"), "config": text("config"), "engine": a("engine"),
                          "length": a("length"), "llm": a("llm"), "frame_interval": 0.0}]),
        Node(package="robotgammon_ros", executable="side_screen", name="side_screen", output="screen"),
        Node(package="robotgammon_ros", executable="voice", name="voice", output="screen",
             parameters=[{"tts": a("tts"), "voice_model": text("voice_model")}]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="rviz2", executable="rviz2", name="rviz2", condition=IfCondition(a("rviz")),
             arguments=["-d", str(share / "config" / "robotgammon.rviz")]),
    ])
