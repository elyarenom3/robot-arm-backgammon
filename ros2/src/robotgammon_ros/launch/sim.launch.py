"""The whole robot on the simulator: sim_rig stands in for the arm, vacuum, camera and
the human opponent; everything else is exactly what runs on the real rig.

    ros2 launch robotgammon_ros sim.launch.py
    ros2 launch robotgammon_ros sim.launch.py length:=3 rviz:=true

Open http://localhost:8765 for the side screen.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("robotgammon_ros"))
    urdf = (share / "urdf" / "roarm_m3.urdf").read_text()
    a = LaunchConfiguration
    calib = "/tmp/robotgammon_sim"

    game = Node(package="robotgammon_ros", executable="game", name="robotgammon_game", output="screen",
                parameters=[{"calib_dir": calib, "config": calib + "/rig.yaml", "wait_for_calibration": 180.0, "engine": a("engine"),
                             "prior": "heuristic", "length": a("length"), "use_cnn": a("use_cnn"),
                             "exit_when_done": True, "out": a("out"), "speedup": a("speedup")}])
    return LaunchDescription([
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("length", default_value="1", description="match length (0 = one money game)"),
        DeclareLaunchArgument("engine", default_value="gnubg:2", description="what the robot plays with"),
        DeclareLaunchArgument("human_engine", default_value="heuristic"),
        DeclareLaunchArgument("use_cnn", default_value="false"),
        DeclareLaunchArgument("fps", default_value="8.0"),
        DeclareLaunchArgument("speedup", default_value="3.0", description="arm speed over the real one's"),
        DeclareLaunchArgument("screen", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("out", default_value="runs/ros-sim"),
        Node(package="robotgammon_ros", executable="sim_rig", name="sim_rig", output="screen",
             parameters=[{"seed": a("seed"), "fps": a("fps"), "calib_dir": calib, "human_engine": a("human_engine")}]),
        game,
        Node(package="robotgammon_ros", executable="side_screen", name="side_screen", output="screen",
             condition=IfCondition(a("screen"))),
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="rviz2", executable="rviz2", name="rviz2", condition=IfCondition(a("rviz")),
             arguments=["-d", str(share / "config" / "robotgammon.rviz")]),
        # When the match is over, so is the launch.
        RegisterEventHandler(OnProcessExit(target_action=game, on_exit=[EmitEvent(event=Shutdown())])),
    ])
