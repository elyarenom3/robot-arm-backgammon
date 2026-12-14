# The ROS 2 side of the robot on ROS 2 Jazzy (Ubuntu 24.04). Build from the repo root:
#
#   docker build -f ros2/Dockerfile -t robotgammon-ros .
#   docker run --rm -it -p 8765:8765 robotgammon-ros ros2 launch robotgammon_ros sim.launch.py
#
# then open http://localhost:8765 and watch the robot play the simulated human.
FROM ros:jazzy-ros-base

SHELL ["/bin/bash", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-numpy python3-scipy python3-yaml python3-pytest \
        ros-jazzy-robot-state-publisher ros-jazzy-tf2-ros-py ros-jazzy-visualization-msgs \
        ros-jazzy-std-srvs ros-jazzy-launch-ros \
    && rm -rf /var/lib/apt/lists/*

# OpenCV from pip: Ubuntu's python3-opencv (4.6) predates the ArUco API I use.
RUN pip install --no-cache-dir --break-system-packages "opencv-contrib-python-headless>=4.8,<4.11"
# gnubg's Python module, for the robot's play. If it won't build here the nodes fall
# back to the heuristic engine and say so.
RUN pip install --no-cache-dir --break-system-packages "gnubg>=1.1.0a16" || echo "no gnubg module"

WORKDIR /robotgammon
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY tests ./tests
RUN pip install --no-cache-dir --break-system-packages --no-deps -e .

WORKDIR /ws
COPY ros2/src ./src
RUN source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --event-handlers console_direct-

COPY ros2/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
