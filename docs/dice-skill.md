# Teaching the arm to roll dice by imitation

The robot rolls its dice with suction: it finds a die in the tray, sucks it up, and
drops it down the tower. That works, and it's what plays games. This is the side
project: use the RoArm-M3's own jaw instead, show it how to pick
a die up and drop it in the tower 60 to 100 times, and see whether a learned policy
(ACT, then SmolVLA) can do it as well as my script.

The jaw and the cup can't both have a go at the moment. The cup is clipped to the fixed
jaw and hangs 15 to 20 mm past its tip, so it touches the die before the jaw can get round
it. Until I find a way to fold it out of the way, demos and trials mean taking the clip
off, and then there's no suction to fall back on either: on the real arm `--vacuum sim`
keeps the gate from waiting for it, and a failed try just counts as failed. In the
simulator the two can share a gripper, which is where the numbers below come from.

Two rules I set up front:

1. **A game never depends on it.** The learned policy runs behind a gate. If it hasn't
   got a grip on the die within 8 seconds, or the jaw reading says it's empty when it
   should be holding something, or it tries to go somewhere it shouldn't, the gate
   takes over: the jaw backs off and the suction cup does the job the normal way.
2. **I report both numbers.** How often the policy got the die down the tower on its
   own, and how often the gate had to rescue it. "The dice always end up in the tower"
   is true with any policy at all, including one that does nothing, so on its own it
   tells you nothing.

## The pieces

| what | where |
|---|---|
| the gate, the scripted jaw policy, the success maths | [learning/skill.py](../src/robotgammon/learning/skill.py) |
| LeRobot v3 datasets: dice demos, and whole games | [learning/recorder.py](../src/robotgammon/learning/recorder.py) |
| a trained ACT or SmolVLA checkpoint behind the same interface | [learning/policy.py](../src/robotgammon/learning/policy.py) |
| teleop demos and trials on the real rig | [rig/skill_commands.py](../src/robotgammon/rig/skill_commands.py) |
| scripted demos in the simulator | [scripts/sim_dice_demos.py](../scripts/sim_dice_demos.py) |
| trials in the simulator | [scripts/eval_dice_skill.py](../scripts/eval_dice_skill.py) |

Install the extra: `pip install -e '.[learning]'` (written against LeRobot 0.5.1).

### What the policy sees and does

- **State and action:** 6 numbers, in the board's own frame so they mean the same thing
  on any table: x, y, z of the gripper tip in mm, pitch and roll in radians, and the jaw
  (1.08 wide open to 3.14 shut). Working in the board frame rather than joint angles
  means the arm's calibration (sag, slop, mount) stays my problem and not the policy's.
- **Image:** the overhead camera cropped to the tray and the tower, 240x320. The crop is
  worked out from the camera calibration, so it moves with the camera.
- **Task string:** "pick up the die and drop it into the dice tower".
- **Rate:** 30 Hz. Every action the policy sends is clipped to the tray-and-tower box,
  to the arm's speed limit (150 mm/s), and to a safe wrist pitch before it reaches the
  arm, and the hand watcher still pauses it if your hand comes near.

## 1. Demonstrations

On the real rig, with the jaw on:

```bash
robotgammon rig record-dice --episodes 80 --torque-off
```

`--torque-off` lets the motors go limp so you can move the arm by hand. Hold it low on
the upper arm so your hand stays out of the camera's crop. The jaw still needs a hand
of its own. The nicer way is a second RoArm-M3 as a leader, with the follower copying
it over ESP-NOW (Waveshare's firmware does that on its own). Then leave
`--torque-off` out, because the recorder only watches: it reads where the arm is 30
times a second and grabs the camera crop alongside. The action for each frame is where
the arm was one frame later.

Each demo: put a die somewhere new in the tray, press enter, do it, press enter once
it's down the tower, keep it or throw it away. Vary where the die sits and which way
up it is, but do the motion the same way each time. A policy copes with a varied
world much better than with a varied teacher.

In the simulator, the script does the demonstrating:

```bash
python scripts/sim_dice_demos.py --episodes 60 --out datasets/sim-dice
```

Lighting, camera noise and how sloppily the script knows where the die is change every
episode, and only the attempts that got the die down the tower are kept. That's the
usual way to stretch a handful of real demos (scripted ones in simulation, with domain
randomisation), done in my own simulator rather than MuJoCo, because mine already has
this arm's sag and stiction in it.

## 2. Training

ACT first. It's small, trains from scratch in a few hours on a GPU, and is the usual
first try for a single task like this:

```bash
lerobot-train \
  --dataset.repo_id=local/robotgammon-dice-teleop --dataset.root=datasets/dice-teleop \
  --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --policy.device=cuda --policy.push_to_hub=false \
  --steps=80000 --batch_size=8 --wandb.enable=false \
  --output_dir=outputs/act-dice
```

Then SmolVLA, fine-tuned from the pretrained base. It expects cameras called `camera1`
to `camera3`, so I rename mine and tell it the other two are missing:

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/robotgammon-dice-teleop --dataset.root=datasets/dice-teleop \
  --rename_map='{"observation.images.overhead": "observation.images.camera1"}' \
  --policy.empty_cameras=2 \
  --policy.device=cuda --policy.push_to_hub=false \
  --steps=20000 --batch_size=32 --wandb.enable=false \
  --output_dir=outputs/smolvla-dice
```

The renaming gets saved with the checkpoint, and `LeRobotPolicy` lets the old camera
name through to it, so nothing else changes at run time.

To mix in the simulated demos, train on both datasets, or train on the simulated ones
first and fine-tune on the real ones.

On a Mac, add `--dataset.video_backend=pyav`: the default video decoder wants ffmpeg
libraries that Homebrew's ffmpeg doesn't always provide.

## 3. Trials

Fifty trials each, on the real rig, die placed fresh each time:

```bash
robotgammon rig dice-skill --policy scripted --trials 50
robotgammon rig dice-skill --policy outputs/act-dice/checkpoints/last/pretrained_model --trials 50 --device cuda
robotgammon rig dice-skill --policy outputs/smolvla-dice/checkpoints/last/pretrained_model --trials 50 --device cuda
```

Each one prints the outcome of every try and a summary like this, and saves every
attempt as JSON under `runs/dice-skill/`:

```
scripted: 50 trials
  policy alone:   44/50 = 88% (95% CI 76-94%)
  fallback:       6/6 rescued
  die in tower:   50/50 either way
  outcomes:       {'no_grasp': 6, 'tower': 44}
  median time when the policy did it: 7.2 s
```

(That one is the scripted policy in the simulator.)

The intervals are Wilson 95% intervals. At 50 trials they're about plus or minus 10
points, so two policies 5 points apart are a tie until there are more trials.

The same thing in the simulator, with no hardware:

```bash
python scripts/eval_dice_skill.py --policy scripted --trials 50
python scripts/eval_dice_skill.py --policy outputs/act-sim-dice/checkpoints/last/pretrained_model --trials 50
```

Once a policy is good enough, it can roll in real games, with the gate behind it:

```bash
robotgammon rig play --dice-policy outputs/act-dice/checkpoints/last/pretrained_model
```

## 4. Every game is training data

```bash
robotgammon rig play --record datasets/games
```

This keeps every robot action of every game as a LeRobot episode: each checker move
("move checkers: 13/7 8/7") and each dice roll, with the arm's command 30 times a
second and the overhead camera. Nothing learns from it yet. But it's the honest way to
build a dataset of real pick-and-place on a crowded board, and it costs nothing
beyond disk space.

## Numbers so far

All in the simulator. The real-arm trials need the jaw fitted and demos recorded,
and they'll go here when they're done.

| policy | where | down the tower on its own | rescued by the gate | in the tower in the end | median time |
|---|---|---|---|---|---|
| scripted jaw | sim, 50 trials | 44/50, 88% (76 to 94%) | 6 of 6 | 50/50 | 7.2 s |
| ACT | sim | not trained yet | | | |
| SmolVLA | sim | not trained yet | | | |

The scripted policy's misses are mostly on the left side of the tray, where it comes
at the die from a direction the calibration grid barely covered. All six were the same
failure: the jaw closed a few millimetres off and came up empty. That's exactly what
the gate is for.

I've checked the whole LeRobot loop end to end on a tiny run: scripted demos written as
a v3 dataset, loaded back by LeRobot, `lerobot-train` fitting ACT on it, and the
checkpoint driving the simulated arm behind the gate. Thirty training steps teach it
nothing, so the gate timed it out at 8 seconds and suction rolled the die. That's the
right answer, and it's what will happen on the real rig with any policy that isn't
ready.
