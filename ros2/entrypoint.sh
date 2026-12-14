#!/bin/bash
# The ROS environment and my workspace, then whatever was asked for.
set -e
source /opt/ros/jazzy/setup.bash
source /ws/install/setup.bash
exec "$@"
