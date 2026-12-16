# The robot on ROS 2

Everything in `src/robotgammon` is plain Python and knows nothing about ROS: the
simulator, the tests and `robotgammon rig play` all run without it. This folder wraps
that code in ROS 2 (Jazzy) nodes, for when you want the robot to be part of a bigger
graph. That means RViz, rosbag, a camera driver someone else maintains, the side
screen on another machine, or swapping my motion code for something else later.

The rule I stuck to: **no ROS imports outside `ros2/`**. The nodes are thin. The
`game` node runs the very same `GameManager`, perception, calibration and
manipulation code as the CLI. It just reaches the arm, the suction cup and the camera
through small adapters (`robotgammon_ros/adapters.py`) that implement the same
interfaces the CLI's drivers implement.

## The graph

```
              /roarm/cmd (ToolPose)                       /camera/image_raw
  ┌────────────┐  ◄──────────────────  ┌──────────────┐  ◄───────────────────  ┌──────────────────┐
  │roarm_driver│  ──────────────────►  │     game     │  ◄─────────────────── │ overhead_camera  │
  │ or sim_rig │  /roarm/feedback      │ GameManager, │  /camera/camera_info  │ (or sim_rig)     │
  └────────────┘  /joint_states        │ perception,  │                       └──────────────────┘
     ▲  /vacuum/set, /vacuum/pressure  │ calibration  │
     └──────────────────────────────── │              │ ──► /robotgammon/events  (GameEvent)
                                       │              │ ──► /robotgammon/board   (BoardState, latched)
                                       │              │ ──► /robotgammon/dice    (DiceReading)
                                       │              │ ──► /robotgammon/markers (MarkerArray)
                                       │              │ ──► /tf_static  board→roarm_base, board→camera_optical
                                       └──────────────┘ ◄── /robotgammon/human   (HumanCommand)
                                                                 ▲
                                    side_screen, voice ──────────┘  (and they listen to /events)
```

| Node | What it is |
|---|---|
| `roarm_driver` | The RoArm-M3 over USB serial or Wi-Fi, plus the suction: the pump and valve on the arm's own lamp socket, or on a relay. Tool-pose commands in; feedback, `/joint_states` and vacuum pressure (if there's a sensor, which my cup hasn't) out; hold/torque/home services. No planning, no backgammon. |
| `overhead_camera` | The USB camera or phone, opened exactly as the CLI opens it. It refuses to start if the picture isn't the size the lens was measured at, because that puts everything a few millimetres out without any other sign. |
| `sim_rig` | Stands in for `roarm_driver` *and* the camera: the simulated arm (with its sag and friction), the physical world, rendered camera frames, and a simulated human who follows the game over the topics, rolls, moves and answers questions. |
| `game` | The brain. Locates the board from the corner markers, loads the arm calibration, plays the match, and publishes everything it decides. |
| `side_screen` | The web page next to the board, as its own node (so it can run on a tablet's host, a laptop, wherever). |
| `voice` | Text to speech for what the robot says, and (with a vosk model) the handful of words it listens for. |
| `monitor` | Prints the game in a terminal; the end-to-end test uses it to know when a game has finished. |

Units follow ROS (metres, radians) on every topic. The adapters convert to the
millimetres the core uses. The arm's commands are in its own firmware frame
(`roarm_base`: on the base axis at shoulder height, x forward), because that is what
the firmware takes. Everything about where the board is lives in the `game` node.

The safety interlock stays where it was. The `game` node watches the overhead camera
for hands and holds the arm mid-move when one gets near the path. Pressing Pause on
the side screen (or saying "pause") reaches it as a `HumanCommand` and stops the arm
at the next setpoint.

## Try it without a robot

The `sim_rig` node makes the whole graph runnable in a container. I build and test
it in the official `ros:jazzy` image:

```bash
docker build -f ros2/Dockerfile -t robotgammon-ros .
docker run --rm -it -p 8765:8765 robotgammon-ros ros2 launch robotgammon_ros sim.launch.py
```

Then open <http://localhost:8765> and watch the robot play the simulated human, or in
a second shell:

```bash
docker exec -it <container> bash -c "source /ws/install/setup.bash && ros2 run robotgammon_ros monitor"
docker exec -it <container> bash -c "source /ws/install/setup.bash && ros2 topic echo /robotgammon/board"
```

`length:=3` plays a 3-point match, `rviz:=true` opens RViz (you need a display for
that, so it's more useful on a native install than in Docker).

## On the real robot

On Ubuntu 24.04 with ROS 2 Jazzy:

```bash
pip install --break-system-packages -e '.[vision,arm,engine]'   # the robotgammon package itself
sudo apt install ros-jazzy-robot-state-publisher
cd ros2 && colcon build && source install/setup.bash
```

Set up and calibrate with the plain CLI first, since that's the same code either way
(the [main README](../README.md#running-the-real-thing) has the whole list):

```bash
robotgammon rig settings
robotgammon rig camera --capture 20
robotgammon rig arm
```

then, from the same folder:

```bash
ros2 launch robotgammon_ros rig.launch.py
```

The nodes read `configs/local.yaml` and `calibration_data/` just as the CLI does, so
where the cup is, how long the suction takes, which camera and how the arm sags all come
along without being typed again. What you might want to change:

| Argument | Default | |
|---|---|---|
| `arm` | `auto` | finds the arm on USB; or `serial:/dev/ttyUSB0`, or `wifi:192.168.4.1` |
| `vacuum` | `arm` | the arm's lamp socket; or `relay:/dev/ttyUSB1`, or `serial:PORT` for a controller with a sensor |
| `device` | the config's | which camera: a number, a path or an address |
| `fps` | `8.0` | how often a picture is published. One at 2592 x 1944 is 15 MB on a topic, so no more than the game needs |
| `config` | `configs/local.yaml` | another settings file |
| `calib_dir` | `calibration_data` | where the CLI left the calibration |
| `engine`, `length` | `gnubg:3`, `5` | what it plays with, and the length of the match |

To use somebody else's camera driver, `camera:=false` leaves mine out, and anything that
publishes `/camera/image_raw` and `/camera/camera_info` will do.
`ros2 run robotgammon_ros camera_info_from_intrinsics` writes my lens calibration as the
YAML file those drivers read.

## What's tested, and what isn't

- `robotgammon_ros/test` runs with plain pytest, no ROS needed (also in the container).
  It covers the unit conversions, the camera and mount transforms, image and
  camera_info round trips, and that the URDF's forward kinematics agree with the
  firmware's to within a micron.
- The whole graph has been run end to end in the container on the simulator, robot
  against simulated human, over the topics above. There the simulated arm moves three
  times as fast as the real one (`speedup:=3`) and the rendered camera runs at 8 fps.
  The last full game: 44 turns in 13.5 minutes, 42 checkers moved by the arm, every one
  picked up first time and landing 0.8 mm off on average, all 22 of the human's moves
  read right first time, and nobody asked for help. A robot turn took 31 s on average
  and 46 s at worst. Even with the arm at triple speed, that's only level with the
  plain simulator at real speed. I haven't pinned down all of the difference yet. My
  best guess is the waits: before every switch of the vacuum I wait for the arm to
  confirm it has applied every setpoint, and that confirmation comes with its
  feedback, 15 times a second (and in the simulator, between rendering frames).
  `robotgammon report runs/ros-sim` prints the full numbers for a run.
- Getting there found a few things. The game node used to run a four-thread executor,
  and since all its callbacks were in the node's default group, which runs one at a
  time, it spun flat out rebuilding its wait set whenever one was queued. That took
  CPU (and the GIL) away from the game itself: a game with the same seed took 19
  minutes, with robot turns of 46 s on average and 94 s at worst. It's single-threaded
  now and uses 27% of a core instead of 66%. Before that, the arm would stop for "something in
  the way" that was the arm itself, because the camera sees it a little behind where
  it was told to be, and because the picture it compared against had been taken with
  the arm hovering over the dice tray. It now masks out its recent path, keeps the old
  picture under the arm when it takes a new one, and parks after rolling. If something
  does stay in its way, it asks instead of giving up.
- **Not tested on hardware yet**: `roarm_driver` against a real arm and
  pump, `overhead_camera` with a real camera (it has published a video file), and the
  voice node with a real microphone. The code under them (serial protocol, suction,
  camera, speech) is the same code the CLI uses, but the ROS wiring for those three
  hasn't touched a real device.
- gnubg's Python module only comes as wheels for x86_64 Linux (and macOS and Windows),
  so on an ARM machine, Docker on an Apple Silicon Mac included, the container has none.
  The robot falls back to the heuristic engine there and says so in the log. On an
  x86_64 machine it installs, and the robot plays gnubg as usual.
- The URDF is cylinders on the right joints, good for RViz, not for collision checking.
  If I ever want MoveIt to plan the arm's paths, that is where to start.
