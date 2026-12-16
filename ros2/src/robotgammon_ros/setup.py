from glob import glob

from setuptools import find_packages, setup

package_name = "robotgammon_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/urdf", glob("urdf/*.urdf")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="elyarenom3",
    maintainer_email="elyarenom3@users.noreply.github.com",
    description="ROS 2 nodes for the backgammon robot",
    license="TBD",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "roarm_driver = robotgammon_ros.driver_node:main",
            "overhead_camera = robotgammon_ros.camera_node:main",
            "sim_rig = robotgammon_ros.sim_node:main",
            "game = robotgammon_ros.game_node:main",
            "side_screen = robotgammon_ros.screen_node:main",
            "voice = robotgammon_ros.voice_node:main",
            "monitor = robotgammon_ros.monitor_node:main",
            "camera_info_from_intrinsics = robotgammon_ros.tools:camera_info_from_intrinsics",
        ],
    },
)
