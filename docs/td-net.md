# My own backgammon net

gnubg plays the robot's moves, because it's better than anything I could train on a
laptop. But I wanted a net of my own, trained from nothing but self-play, the way
TD-Gammon did it in 1992 and PureTD did it again more recently with modern tools.
This is that net, how it's trained, how I measure it, and where it stands. Short
version: it plays decently and it's a long way off gnubg.

## What's in it

| piece | where |
|---|---|
| a fast move generator for batches of positions (numba) | [td/fastmoves.py](../src/robotgammon/td/fastmoves.py) |
| inputs | [td/encoding.py](../src/robotgammon/td/encoding.py) |
| the net | [td/net.py](../src/robotgammon/td/net.py) |
| self-play training | [td/trainer.py](../src/robotgammon/td/trainer.py), [scripts/train_td.py](../scripts/train_td.py) |
| the net as an engine, with 1-ply search and the bear-off database | [td/agent.py](../src/robotgammon/td/agent.py) |
| fine-tuning on gnubg's opinion | [td/distill.py](../src/robotgammon/td/distill.py) |

**Inputs.** Tesauro's 196: for each point and each side, four units (at least one
checker, at least two, at least three, and half of however many more), plus the bar
and borne-off checkers. The board is always seen by the player on roll.

**Outputs.** Five probabilities for the player on roll: win, win a gammon, win a
backgammon, lose a gammon, lose a backgammon. The net actually predicts a chain of
conditionals (gammon given a win, and so on) and multiplies them out, so it can't
claim more gammons than wins. Plain sigmoids can, and that makes cube decisions go
strange.

**Self-play.** 512 games at once. Every turn, every game's legal moves are generated
in one batch, the net scores every resulting position in one pass, and each game takes
its best. Every position someone faced before rolling becomes a training example.

**Targets.** Two kinds:

- *sampled*: the value of the position the game actually reached after one roll of the
  dice (TD(0), as in TD-Gammon);
- *exact*: the average over all 21 possible rolls of the best position reachable with
  each. That takes the dice noise out of the target. PureTD credits this change most,
  and it costs about 21 times as many evaluations.

Then one pass of Adam over the round's positions, with cross-entropy on the five
outputs and a learning rate that decays geometrically.

## How I measure it

- **Points a game** against gnubg 0-ply over 1000 cubeless money games, with paired
  dice: each sequence of rolls is played twice with the seats swapped, which takes most
  of the luck out. The interval is a 95% bootstrap over the pairs.
- **PR**, the error rate humans get quoted: in 100 games against gnubg 0-ply, gnubg
  3-ply scores every checker play my net makes, and PR is the average equity lost per
  decision, times 500.
- During training, a quicker 300-game duel every few rounds, against my heuristic
  player and against gnubg 0-ply. The best checkpoint is kept.

```bash
python scripts/train_td.py --hidden 256,256 --rounds 1500 --games 512 --eval-gnubg --out runs/td/sampled_256
python scripts/bench_engines.py --engines net:runs/td/sampled_256/best.pt --baseline gnubg:0 --reference gnubg:3 --games 1000 --pr-games 100
```

## Where it stands

The first real run: a 256x256 net, sampled targets, 1500 rounds of 512 games (768,000
games, 52 million positions), 1.1 hours on my laptop's CPU.

| rounds | games | points a game against my heuristic | against gnubg 0-ply |
|---|---|---|---|
| 100 | 51k | -0.77 | -1.76 |
| 300 | 154k | -0.12 | -1.45 |
| 500 | 256k | +0.68 | -0.58 |
| 800 | 410k | +0.83 | -0.40 |
| 1100 | 563k | +0.97 | -0.23 |
| 1500 | 768k | +0.85 | -0.38 |

(300 games each, so each number is give or take about 0.12.)

Over 1000 games, the best checkpoint loses 0.25 points a game to gnubg 0-ply (0.17 to
0.33) and plays at PR 9.6. That's a reasonable intermediate player. Measured the same
way, wildbg plays at 3.5 and gnubg 0-ply at 1.7. I'd like mine between gnubg 1-ply
and 2-ply one day. That needs a bigger net, many more games and a GPU for days, and
this was an hour on a laptop.

Looking one roll ahead helps a lot: for its best eight moves at 0-ply, the net
averages over the opponent's 21 rolls the value after their best reply. That takes
its PR from 9.6 to 5.1, at 42 decisions a second instead of 1940.

## Do exact targets help?

PureTD says they matter most, so I tried. Two copies of that checkpoint, 300 more rounds
each (154,000 games), no exploration, the same learning rates. One kept learning from the
position the game really reached, the other from the average over all 21 rolls.

| | PR, 100 games | points a game against gnubg 0-ply, 1000 games | against where they started, 4000 games |
|---|---|---|---|
| where they started | 9.6 | -0.25 (-0.33 to -0.17) | |
| sampled targets | 8.3 | -0.28 (-0.36 to -0.20) | +0.09 (0.05 to 0.13) |
| exact targets | 8.1 | -0.25 (-0.33 to -0.17) | +0.09 (0.05 to 0.13) |

More training helped both, by the same amount. Against each other, over 4000 games, they
come out level: -0.01 points a game for the exact one (-0.04 to +0.02). An exact round
took something like ten times as long, 30 to 50 seconds instead of 4, so for my money it's
sampled targets and more games.

That isn't PureTD being wrong. Taking the dice noise out should matter most when the noise
is what's holding the net back, and I only tried it at the end, with a small net that had
nearly levelled off and a learning rate low enough to average the noise out by itself.
Trying it from the very first round would be the fair test.

## Fine-tuning on gnubg's opinion

The cheap way to borrow some of gnubg's strength: take 200,000 positions from the
net's own games, have gnubg 2-ply evaluate each one (8 ms apiece, so half an hour), and
train on its numbers with the same loss. I keep a tenth of the positions back to check
against, and I keep the labels, so trying different settings costs minutes, not
another half hour.

```bash
python scripts/train_td.py --resume runs/td/sampled_256/best.pt --distill 200000 \
    --distill-epochs 30 --lr 3e-4 --labels runs/td/labels_2ply_200k.npz \
    --rounds 0 --out runs/td/distilled_256_long
```

Thirty passes bring the net's probabilities from 0.0185 to 0.0084 away from gnubg's
on the positions it never trained on (mean absolute difference), and it was still
creeping down. Ten passes at a third of the learning rate only got to 0.0121.

| | PR, 100 games | points a game against gnubg 0-ply, 1000 games |
|---|---|---|
| self-play only | 9.6 | -0.25 (-0.33 to -0.17) |
| then fine-tuned | 6.2 | -0.24 (-0.31 to -0.16) |

The PR drop is real, but against gnubg 0-ply the two look the same, which puzzled me.
A third off the error rate should be worth something like 0.1 to 0.15 points a game.
That's the same size as the noise in 1000 games, though, so I played the two nets
against each other instead: over 4000 paired games, the fine-tuned one wins by 0.08
points a game (0.04 to 0.12). So it is better, by about what the PR says, and 1000
games against gnubg just can't see that.

## Both at once

The fine-tuned net can look one roll ahead too (put `:1` after the checkpoint's name):

| PR, 100 games | as it is | looking one roll ahead |
|---|---|---|
| self-play only | 9.6 | 5.1 |
| then fine-tuned | 6.2 | 3.4 |

Looking ahead takes nearly half off the PR either way, so the two add up instead of fixing
the same mistakes twice. 3.4 is level with wildbg (3.5) and twice gnubg 0-ply (1.7). It
manages 55 decisions a second, which is plenty for a robot that takes a minute to move its
checkers.

Against gnubg 0-ply it loses 0.15 points a game (0.08 to 0.23), the same as the original net
does when it looks ahead. wildbg only loses 0.04 (-0.12 to +0.03), so it may still be the
better player of the two. 1000 games isn't enough to say.

## A bug worth writing down

Exploration was meant to be epsilon-greedy: 5% of the time, play a random move. I
implemented it by giving each candidate move a 5% chance of a big random bonus. A
typical position has about 20 candidate moves, so most positions had at least one
bonus, and **half of all moves were random**, not 5%. The first run survived because
epsilon decayed to zero over its first 200 rounds. But when I resumed training with
epsilon back at 0.05, the sampled-target net got steadily worse, because a sampled
target learns the value of the moves actually played, random ones included. An exact
target is the value of the best move after every roll, so it doesn't care what was
played, and wouldn't have shown the problem. There's a test for it now.
