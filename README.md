# robot-arm-backgammon

I want someone to play backgammon against. My friends have, unreasonably,
got other things to do. So I'm building the opponent, a small robot arm on the other
side of a real board, with a camera over the table, that rolls its own dice, moves
its own checkers, keeps track of everything I do, and plays properly well.

## how it works 

this is my arm: [Waveshare RoArm-M3](https://www.waveshare.com/wiki/RoArm-M3) 
the extra hardware is a camera over the board, a little suction hand (a pump, a valve and a
rubber cup, all running off the arm itself) and a few 3D-printed parts, mostly for the dice.
the full list is [further down](#running-the-real-thing).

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
at 3-ply, which is far stronger than me. I also trained my own net by self-play, PureTD style (temporal-difference learning, the way TD-Gammon did it, with a few modern tricks). It's the bit I'm proudest of and the bit that's still learning. Right now a 256x256 net, after about 770,000 games against itself, beats my
hand-written heuristic player by roughly 0.9 points a game and loses to gnubg 0-ply by
0.2 to 0.4. 

**The eyes.** One overhead camera. ArUco markers on the board corners tell it exactly
where the board is, every time it starts, so a nudged tripod costs nothing. A checker
detector finds the checkers. And it doesn't just count
them. It knows the position before your turn and the dice you rolled, so it asks
*which legal move best explains what I'm looking at?* That's a small Bayesian
estimate over every legal play, plus "you're not finished yet" states, which makes it
shrug off a missed checker or a hand in the way. It also won't accept a move while
anything looks like it's still in motion. Dice are read by a little CNN trained
entirely on rendered images (98.5% on held-out renders, and it flags cocked dice
rather than guessing), with a classical pip-counting reader as backup.

**The hands.** The RoArm-M3 is a lovely, (relatively) cheap, slightly floppy arm. It sags under its
own weight and every joint has a bit of slop, so "go to x, y" lands a millimetre or
three off, differently in different places. Checkers are 35 mm across and a crowded
point leaves very little room. So the arm calibrates itself against the camera: it carries
a checker to a grid of spots, looks where each one really landed, and fits a
Gaussian-process map of how far off it goes where. It then aims off by however
much it's going to miss. In simulation that takes a median error of about 2 mm down to
between 0.6 and 0.9 mm, and the real thing gets measured as soon as the arm is clamped
down. It also approaches every spot the same way (so the slop always settles the same
side) and swings round its own base instead of reaching through it.

The hand is a little pump, a valve and a 10 mm bellows cup stuck to the side of the
gripper, all on the arm's own lamp socket. Switch the lamp on and it grips, switch it off
and it lets go. It picks up checkers and dice alike. What it can't do is feel whether it
has hold of anything, so the camera does that job: after every checker the robot looks
whether it arrived, and if the cup came up empty it goes back, presses a bit deeper and
tries again.

 A side screen (a web page, so any tablet or laptop on the network
works) shows the board, the dice, what the robot thinks of its options, and big
buttons for Done, Double and Pause. The robot speaks through whatever text-to-speech
the machine has, and can listen for a handful of words ("done", "double", "pause",
"take", "drop") with an offline speech model. Run it with `--llm` and an API key and a
language model rewrites its comments so they're less repetitive. Without one, it uses its own
templates and is just a bit more dry.

Most of this was built against a simulated table: a simulated arm
that sags and sticks like the real one, a physics-ish world where dropped checkers
slide off neighbours and dice land cocked against the tray wall, a renderer that
draws what the overhead camera would see, and a simulated human who rolls, moves
(sometimes stopping halfway to think), doubles and answers questions. Full games run
end to end: robot against simulated human, camera in the loop, zero misread moves
in the games I've run.

## Try it without a robot

```bash
python3 -m venv .venv
source .venv/bin/activate             # in every new terminal, or Python won't find numpy and friends
pip install -e '.[dev]'

robotgammon play                      # play the engine in the terminal
robotgammon sim --ui                  # watch the robot play a simulated human; side screen on :8765
robotgammon report runs/sim           # how that went: arm, camera, dice, help needed, your PR
robotgammon duel gnubg:0 heuristic    # engines against each other, with paired dice
```

If `robotgammon` can't find its own package on a Mac, it's iCloud. It hides whatever is
in a folder like `.venv` when the project is on a synced Desktop, and Python 3.13 skips
the hidden file that says where the package is. A plain link does the same job:
`ln -s "$PWD/src/robotgammon" .venv/lib/python3*/site-packages/`.

There's a ROS 2 version of the whole robot too, which runs the same code wrapped in
nodes. It's in [ros2/](ros2/README.md), with a Docker image that plays a full
simulated game.

## Running the real thing

What I'm using:

- Waveshare RoArm-M3 (USB serial or its own Wi-Fi), clamped to the table
- a 12 V pump and a 3-way valve, plugged into the arm's lamp socket, and a 10 mm bellows
  suction cup on the gripper's fixed jaw ([wiring](hardware/wiring.md),
  [putting it together](hardware/README.md#the-hand))
- an overhead camera on a stand, looking straight down: a phone will do, or a USB camera
- an ordinary board (37 mm points) with four ArUco markers on its corners
- a printed dice tower and dice tray beside the arm, and a printed tray for its
  borne-off checkers ([hardware](hardware/README.md), with the full parts list)
- flat-pipped casino dice (suction cups and drilled pips don't get on)

First the things that only need doing once, when the hand goes on and the camera goes up.
My numbers go into `configs/local.yaml`, on top of [configs/rig.yaml](configs/rig.yaml):

```bash
python scripts/suction_test.py cycles 30                    # can the arm's socket carry the pump?
python scripts/measure_tool.py --write configs/local.yaml   # touch a dot six ways: where is the cup?
python scripts/jog.py                                       # drive the cup by typing: how high is the board?
robotgammon rig sheets                                      # corner markers and the ChArUco board, to print
python scripts/camera_check.py --watch                      # which way to move the camera, and is the light right?
robotgammon rig camera --capture 20                         # wave the ChArUco board under it
robotgammon rig settings                                    # do all those numbers make sense together?
```

Then calibrate and play:

```bash
robotgammon rig arm                     # the arm calibrates itself with a checker
robotgammon rig check                   # quick accuracy check (run rig arm again if it's drifted)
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

With the cup off and the arm's own jaw free, it can also learn to roll its dice by
imitation: [docs/dice-skill.md](docs/dice-skill.md).

## How good is it, so far

Everything below is measured, and all of it is in simulation, because the real arm
hasn't played yet. The real numbers will replace these as they come in.

**The eyes** (`scripts/bench_perception.py`: 3000 rendered positions, six camera
poses, checkers put down up to 2.5 mm crooked, one frame each):

| | |
|---|---|
| each point's checker count right | 99.8% |
| whole board right, counting what it sees | 93.6% |
| whole board right, asking "which legal move was that?" | 2999 of 3000 |
| sure enough from one frame to accept the move, and right | 98.4% |
| sure enough to accept, and wrong | 0 of 3000 |
| dice read right (300 throws) | 94.5%, and 0 read wrong |
| cocked dice caught | 96.8% |

The second and third rows are the argument for the Bayesian bit. Counting checkers gets
nearly every point right, but a board has 26 places to get wrong, so about one picture
in sixteen has a mistake in it somewhere. Knowing which moves were legal fixes all but
one of those, and that one it knew it wasn't sure about (0.64, and it needs 0.97), so in
a game it would have looked again or asked, not played on. Nothing wrong got through in
3000 tries, which puts the rate at no more than about 1 in 1000 (95% confidence). These
are rendered pictures, though, and a real camera in a real room will do worse. If it
misses one checker in twenty, it's sure and right 87% of the time from one frame, and
in 3000 tries it was sure and wrong three times. The dice reader never misreads a flat
die. When it's unsure it rerolls, which costs half a minute, not a game.

It used to be a lot worse. Counting got the whole board right only half the time, because
black checkers on dark points hardly stand out, and it now takes a second look for
anything the same colour as the checkers it's sure of. White and black used to be split
at a fixed brightness, so in a dim room every white checker would have turned black. Now
it splits them by what's in the picture. Light still matters: much dimmer or much
brighter than the light it expects and it starts missing checkers. `camera_check.py`
says when that's the case.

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
| my TD net, fine-tuned and looking one roll ahead | 55 | 3.4 | -0.15 (-0.23 to -0.08) |
| wildbg | 600 | 3.5 | -0.04 (-0.12 to +0.03) |
| my TD net, looking one roll ahead | 42 | 5.1 | -0.15 (-0.23 to -0.07) |
| my TD net, fine-tuned on gnubg 2-ply | 1760 | 6.2 | -0.24 (-0.31 to -0.16) |
| my TD net | 1940 | 9.6 | -0.25 (-0.33 to -0.17) |
| my heuristic player | 2570 | 25.3 | -1.14 (-1.21 to -1.06) |

gnubg's higher plies don't measurably beat its own 0-ply over 1000 games. Its 0-ply
is already very good, and the gap is smaller than the noise. wildbg is level with it
too, which surprised me less once I'd built it with its real nets. The ones in its main
repo are small placeholders, and with those it plays at PR 15
([docker/wildbg.Dockerfile](docker/wildbg.Dockerfile) builds it properly). On its own, my
net is a long way behind all of them. Letting it look one roll ahead (for its best eight moves,
every roll the opponent could get and their best reply to each) nearly halves its PR
and makes it 45 times slower. Fine-tuning it on gnubg's opinion of 200,000 positions
takes a third off its PR at full speed. Do both and it gets to 3.4, level with wildbg.
None of this is big enough to show clearly over 1000 games against gnubg, but the
fine-tuned net beats the original by 0.08 points a game (0.04 to 0.12) when they play
each other 4000 times. More in [docs/td-net.md](docs/td-net.md).

Both engines also referee my move generator. On 100,000 random positions with random
dice, mine lists exactly the same legal moves as gnubg and as wildbg, every time.

**The hands** (`scripts/bench_primitives.py`: 1000 random moves on the simulated
table, with hits, the bar and bearing off, 2315 checkers in all). Every move came out
right, every checker was picked up first time, and they landed 0.72 mm from where the
arm aimed on average, 1.5 mm at the 95th percentile and 3.8 mm at worst, at about 12
seconds a checker. That's the simulator's idea of the arm, sag, slop and all, and of a
cup that always seals when it lands flat, after the same calibration the real one does.
The real arm gets the same test as soon as it's clamped down.

**The whole game** (`robotgammon sim`: a full game against a simulated
human, rendered camera, the dice CNN, gnubg 3-ply, then `robotgammon report`). The
arm moved 57 checkers. It picked every one up first time, and they landed 0.8 mm off
their spot on average, 1.7 mm at the 95th percentile and 3.6 mm at worst, measured by the
camera. Two were far enough off to put right. The simulated arm keeps its own clock at
the real arm's speed, so turn times there are what the real arm would take plus all the
computing:

| | |
|---|---|
| a robot turn | 61 s on average, 96 s at the 95th percentile, 104 s at worst |
| of which: rolling both dice down the tower | 30 s |
| moving the checkers | 29 s (12.5 s a checker) |
| checking the board afterwards | 3 s |
| reading the dice, thinking, looking | about half a second all together |

That's slow, and on purpose: 150 mm a second between places while I get to know the arm
(`safety.max_speed`). An earlier version of this table said 28 seconds. That was wrong.
The simulated arm was moving three times faster than the real one is allowed to.

It got all of the human's moves right and never asked for help. Once it had to ask which
move they'd played. The last bit of that one went from a stack of nine onto a stack of
five, and from above you can't see how high a stack is, so it couldn't tell whether
they'd finished. The robot won, 1-0. The tower's 110 dice passed a chi-square test (p = 0.31),
which says little with so few.

Simulated games are also where the bugs turn up. The arm stayed hovering over the dice
tray after rolling, so when it had no move it hid the human's next roll from the camera.
The hand watcher's reference picture had the arm in it, so once the arm moved off, the
spot it had covered looked like a hand. The first checker you get hit would have landed
on the edge of the doubling cube, which nothing noticed until I made the simulated cube
solid. And if you left the robot's checker on the wrong bit of the bar, it picked up thin
air, put it down with great care and was sure it had moved. After that one I had it play
200 quick games without a camera, 11,000 checkers: it never lost one. It asked for help
nine times, eight of them over a cocked die it couldn't get hold of.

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
  bench/        setting up the hand and the camera: what the scripts for that are made of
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
scripts/        setting up the hand and the camera, training the TD net and the dice CNN, benchmarks, rendering the parts
configs/        rig.yaml: board size, where everything sits, the arm's mount
hardware/       the hand, printed parts (OpenSCAD), parts list, wiring
```

## Status

Software: playing full games in simulation, every part tested (`pytest`), and the
same in ROS 2. The real rig code is written and runs against the simulated arm, and
the printed parts are designed, but the physical arm hasn't played its first real game
yet. That's next. After that: real demos for the dice skill, and more training for
my net until it stops losing to gnubg.
