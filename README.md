# robot-arm-backgammon

I want someone to play backgammon against.

Not an app. Apps are fine, but I want the clack of checkers, dice bouncing off a tray
wall, and an opponent sitting across the table who takes a while over a tough
double and then says something mildly smug about it. My friends have, unreasonably,
got other things to do. So I'm building the opponent: a small robot arm on the other
side of a real board, with a camera over the table, that rolls its own dice, moves
its own checkers, keeps track of everything I do, and plays properly well.

This repo is that robot: the brain, the eyes, the hands, the mouth, and a simulator
good enough that most of it was built and tested before the arm ever moved a checker.

## What it actually does

You sit on one side of an ordinary backgammon board. On the other side is a
[Waveshare RoArm-M3](https://www.waveshare.com/wiki/RoArm-M3) with a suction cup
where its gripper would be, and a camera looks down at the whole table.

- **You** roll your dice into the tray and move your checkers by hand, like a normal
  person. Nothing to press, though there's a side screen with buttons if you want them.
- **It** watches. It works out which legal move you played from the overhead camera,
  even when your hand is in the way or you put a checker down a bit crooked.
- **It** rolls its own dice: it picks them out of the tray and drops them down a
  little dice tower, then reads them. A cocked die gets rerolled, same as at a real table.
- **It** moves its own checkers with the suction cup, hits yours onto the bar, and
  bears off into its own tray.
- **It** handles the cube: it offers doubles, takes or drops yours, and knows about the
  Crawford rule and match scores.
- **It** talks: what it rolled, what it played, the occasional comment on your move
  (judged by how much equity you just threw away), out loud and on the side screen.
- **It** stops if your hand gets near where it's going, and holds still if you press
  Pause or say "pause".

## How it works (the short version)

**The brain.** The robot plays with [GNU Backgammon](https://www.gnu.org/software/gnubg/)
at 3-ply, which is far stronger than me and probably than you. I also trained my own
net by self-play, PureTD style (temporal-difference learning, the way TD-Gammon did it,
with a few modern tricks). It's the bit I'm proudest of and the bit that's still
learning. Right now a 256x256 net, after about 770,000 games against itself, beats my
hand-written heuristic player by roughly 0.9 points a game and loses to gnubg 0-ply by
0.2 to 0.4. So gnubg drives the robot for now, and the net is the thing I keep
training.

**The eyes.** One overhead camera. ArUco markers on the board corners tell it exactly
where the board is, every time it starts, so a nudged tripod costs nothing. A checker
detector finds the checkers. The fun part is what comes next: it doesn't just count
them. It knows the position before your turn and the dice you rolled, so it asks
*which legal move best explains what I'm looking at?* That's a small Bayesian
estimate over every legal play, plus "you're not finished yet" states, which makes it
shrug off a missed checker or a hand in the way. It also won't accept a move while
anything looks like it's still in motion. Dice are read by a little CNN trained
entirely on rendered images (98.5% on held-out renders, and it flags cocked dice
rather than guessing), with a classical pip-counting reader as backup.

**The hands.** The RoArm-M3 is a lovely, cheap, slightly floppy arm. It sags under its
own weight and every joint has a bit of slop, so "go to x, y" lands a millimetre or
three off, differently in different places. Checkers are 35 mm across and a crowded
point leaves very little room. So the arm calibrates itself against the camera: it carries
a checker to a grid of spots, looks where each one really landed, and fits an affine
model plus a Gaussian-process map of what's left over. It then aims off by however
much it's going to miss. In simulation that took a 1.6 mm median error down to about
1 mm, and the real thing gets measured as soon as the arm is clamped down. It also
approaches every spot the same way (so the slop always settles the same side), swings
round its own base instead of reaching through it, and checks that every checker
actually landed where it meant it to.

**The mouth.** A side screen (a web page, so any tablet or laptop on the network
works) shows the board, the dice, what the robot thinks of its options, and big
buttons for Done, Double and Pause. The robot speaks through whatever text-to-speech
the machine has, and can listen for a handful of words ("done", "double", "pause",
"take", "drop") with an offline speech model. Run it with `--llm` and an API key and a
language model rewrites its comments so they're less repetitive. Without one, it uses its own
templates and is merely a bit dry.

**The simulator.** Most of this was built against a simulated table: a simulated arm
that sags and sticks like the real one, a physics-ish world where dropped checkers
slide off neighbours and dice land cocked against the tray wall, a renderer that
draws what the overhead camera would see, and a simulated human who rolls, moves
(sometimes stopping halfway to think), doubles and answers questions. Full games run
end to end: robot against simulated human, camera in the loop, zero misread moves
in the games I've run.

## Try it without a robot

```bash
pip install -e '.[dev]'

robotgammon play                      # play the engine in the terminal
robotgammon sim --ui                  # watch the robot play a simulated human; side screen on :8765
robotgammon report runs/sim           # how that went: arm, camera, dice, help needed, your PR
robotgammon duel gnubg:0 heuristic    # engines against each other, with paired dice
```

There's a ROS 2 version of the whole robot too, which runs the same code wrapped in
nodes. It's in [ros2/](ros2/README.md), with a Docker image that plays a full
simulated game.

## Running the real thing

What I'm using:

- Waveshare RoArm-M3 (USB serial or its own Wi-Fi), clamped to the table
- a small vacuum pump, solenoid valve and pressure sensor on a microcontroller
  ([wiring](hardware/wiring.md), [firmware](hardware/firmware/vacuum)), feeding a 15 mm
  bellows suction cup
- an overhead USB camera, 1080p, on a stand looking straight down
- an ordinary board (37 mm points) with four ArUco markers on its corners
- a printed dice tower and dice tray beside the arm, and a printed tray for its
  borne-off checkers ([hardware](hardware/README.md), with the full parts list)
- flat-pipped casino dice (suction cups and drilled pips don't get on)

Then calibrate once and play:

```bash
robotgammon rig sheets                  # corner markers and the ChArUco board, to print
robotgammon rig camera --capture 20     # wave the ChArUco board under the camera
robotgammon rig arm                     # the arm calibrates itself with a checker
robotgammon rig check                   # quick accuracy check (refit if it's drifted)
robotgammon rig play --length 5         # a 5-point match
```

`rig play` serves the side screen on your network, speaks if it can, and saves the
match as `.sgf` and `.mat` (so gnubg can tell you everything you did wrong) plus a
turn-by-turn log of what the robot saw and how sure it was. After each game it tells
you your PR and puts your three most expensive moves on the side screen, which is
either useful or rude depending on how the game went.

`robotgammon report runs/rig` turns a session's logs into the numbers I care about:
how often the arm picked a checker first try, how far off it put them down (measured
by the camera with the arm out of the way), how long a checker and a turn take, how
often the dice landed cocked, how often somebody had to step in and how long between
those, a chi-square test on every die the tower has produced, and your PR per game
with your worst moves.

If you fit the arm's own jaw, it can also learn to roll its dice by imitation, with
suction as the safety net: [docs/dice-skill.md](docs/dice-skill.md).

## How good is it, so far

Everything below is measured, and all of it is in simulation, because the real arm
hasn't played yet. The real numbers will replace these as they come in.

**The eyes** (`scripts/bench_perception.py`: 3000 rendered positions, six camera
poses, checkers put down up to 2.5 mm crooked, one frame each):

| | |
|---|---|
| each point's checker count right | 97.5% |
| whole board right, counting what it sees | 52.3% |
| whole board right, asking "which legal move was that?" | 98.5% |
| sure enough from one frame to accept the move, and right | 93.2% |
| sure enough to accept, and wrong | 0 of 3000 |
| dice read right (300 throws) | 96.0%, and 0 read wrong |
| cocked dice caught | 94.0% |

The second and third rows are the whole argument for the Bayesian bit. Counting
checkers gets nearly every point right, but a board has 26 places to get wrong, so
the count is only exactly right about half the time. Knowing which moves were legal
gets it to 98.5%. What matters in a game is the next pair. Every time it got the
board wrong it knew it wasn't sure (the most confident miss was 0.95, and it needs
0.97), so in a game it would have looked again or asked, not played on. Nothing
wrong got through in 3000 tries, which puts the rate at no more than about 1 in
1000 (95% confidence). The dice reader
never misreads a flat die. When it's unsure it rerolls, which costs a few seconds,
not a game.

**The brain** (`scripts/bench_engines.py`: 1000 money games each against gnubg
0-ply, paired dice, no cube; PR is the average error per move times 500, over about
2200 moves in 100 games, scored by gnubg 3-ply, and lower is better. World-class
humans are around 3 to 4):

| engine | decisions a second | PR | points a game against gnubg 0-ply |
|---|---|---|---|
| gnubg 3-ply (what the robot plays) | 6.5 | (the reference) | +0.02 (-0.12 to +0.15), 300 games |
| gnubg 2-ply | 23 | 0.3 | +0.01 (-0.07 to +0.08) |
| gnubg 1-ply | 310 | 0.6 | +0.01 (-0.07 to +0.08) |
| gnubg 0-ply | 2245 | 1.7 | (the opponent) |
| wildbg | 600 | 3.5 | -0.04 (-0.12 to +0.03) |
| my TD net, looking one roll ahead | 42 | 5.1 | -0.15 (-0.23 to -0.07) |
| my TD net, fine-tuned on gnubg 2-ply | 1760 | 6.2 | -0.24 (-0.31 to -0.16) |
| my TD net | 1940 | 9.6 | -0.25 (-0.33 to -0.17) |
| my heuristic player | 2570 | 25.3 | -1.14 (-1.21 to -1.06) |

gnubg's higher plies don't measurably beat its own 0-ply over 1000 games. Its 0-ply
is already very good, and the gap is smaller than the noise. wildbg is level with it
too, which surprised me less once I'd built it with its real nets. The ones in its main
repo are small placeholders, and with those it plays at PR 15
([docker/wildbg.Dockerfile](docker/wildbg.Dockerfile) builds it properly). My net is a
long way behind all of them. Letting it look one roll ahead (for its best eight moves,
every roll the opponent could get and their best reply to each) nearly halves its PR
and makes it 45 times slower. Fine-tuning it on gnubg's opinion of 200,000 positions
takes a third off its PR at full speed. Neither gain is big enough to show clearly
over 1000 games against gnubg, but the fine-tuned net beats the original by 0.08
points a game (0.04 to 0.12) when they play each other 4000 times. More in
[docs/td-net.md](docs/td-net.md).

Both engines also referee my move generator. On 100,000 random positions with random
dice, mine lists exactly the same legal moves as gnubg and as wildbg, every time.

**The hands** (`scripts/bench_primitives.py`: 1000 random moves on the simulated
table, with hits, the bar and bearing off, 2315 checkers in all). Every move came out
right, every checker was picked up first time, and they landed 0.83 mm from where the
arm aimed on average, 1.65 mm at the 95th percentile and 3.8 mm at worst. That's the
simulator's idea of the arm, sag, slop and all, after the same calibration the real
one does. The real arm gets the same test as soon as it's clamped down.

**The whole game** (`robotgammon sim`: a full game against a simulated
human, rendered camera, the dice CNN, gnubg 3-ply, then `robotgammon report`). The
arm moved 52 checkers. It picked every one up first time, and they landed 0.8 mm off
their spot on average, 1.6 mm at the 95th percentile, measured by the camera. One was
far enough off to put right. The simulated arm keeps its own clock at the real arm's
speed, so turn times there are what the real arm would take plus all the computing:

| | |
|---|---|
| a robot turn | 28 s on average, 38 s at the 95th percentile, 44 s at worst |
| of which: rolling both dice down the tower | 14.8 s |
| moving the checkers | 10.9 s (4.6 s a checker) |
| checking the board afterwards | 2.2 s |
| reading the dice, thinking, looking | under a second all together |

It read all 29 of the human's moves right with no questions, and asked for help once:
the cup failed twice on a die that had landed cocked against the tray wall, which the
arm was trying to pick up to roll again. The tower's 122 dice passed a chi-square test
(p = 0.64), which says little with so few. Getting there found three bugs, all fixed.
The arm stayed hovering over the dice tray after rolling, so when it had no move it
hid the human's next roll from the camera. The hand watcher's reference picture had the arm
in it, so once the arm moved off, the spot it had covered looked like a hand. And
the hand check waited for a fresh camera frame five times a second, so the arm kept
stopping to wait for the camera.

**Rolling dice by imitation** has its own write-up: [docs/dice-skill.md](docs/dice-skill.md).
The scripted jaw gets 88% of dice down the tower on its own, and the suction fallback
gets the rest.

## Where things are

```
src/robotgammon/
  core/         board, legal moves, match play, cube, gnubg IDs, match equity
  engine/       gnubg, wildbg, a heuristic player, bear-off database
  td/           my self-play trainer and its net
  arm/          RoArm-M3 protocol and driver, kinematics, motion, sag model, simulated arm, vacuum
  calibration/  camera calibration, the arm's error model, the calibration routine
  manip/        turning a move into picks and places, and checking each one
  perception/   board finder, checker detector, dice and cube readers, hand watcher, board-state estimator, renderer
  manager/      the game itself: whose turn, what to watch for, when to ask for help
  sim/          simulated world, arm, human, and full simulated sessions
  ui/           side screen, speech, commentary, the post-game report
  eval/         engine duels, error rates and PR, session reports
  rig/          config, geometry, and the real-rig commands
  learning/     the learned dice skill, its safety gate, and LeRobot datasets
ros2/           the ROS 2 nodes (they wrap the above; nothing above imports ROS)
docs/           longer write-ups (rolling dice by imitation)
scripts/        training the TD net and the dice CNN, fitting the camera's confusion model, benchmarks, rendering the parts
configs/        rig.yaml: board size, where everything sits, the arm's mount
hardware/       printed parts (OpenSCAD), parts list, wiring, vacuum controller firmware
```

## Status

Software: playing full games in simulation, every part tested (`pytest`), and the
same in ROS 2. The real rig code is written and runs against the simulated arm, and
the printed parts are designed, but the physical arm hasn't played its first real game
yet. That's next. After that: real demos for the dice skill, and more training for
my net until it stops losing to gnubg.

If it ever beats me, I'll pretend I let it.
