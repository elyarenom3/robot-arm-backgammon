# Parts list

Everything the robot is made of, apart from the computer it runs on. The arm is
nearly all of the cost; everything else is small parts.

## The arm

| What | How many | Notes |
|---|---|---|
| Waveshare RoArm-M3 (S or Pro) | 1 | comes with its own 12 V supply and USB cable |
| Riser for the arm | 1 | 50 mm of MDF or plywood, screwed to the arm's base and clamped to the table. Not strictly needed, but the far corners are easier to reach with it. `arm_mount.shoulder_height` is how far the board ends up below the arm's shoulder |
| G-clamps | 2 | the arm must not move relative to the board, ever |

## Suction

The whole hand is one switch: the pump and the valve sit side by side on the arm's own
12 V lamp socket, so switching it on grips and switching it off drops.

| What | How many | Notes |
|---|---|---|
| 12 V mini diaphragm vacuum pump | 1 | under 0.4 A, about −56 kPa, the kind that goes into blood pressure monitors |
| 12 V 3-way mini solenoid valve, 0.2 A | 1 | joins the cup to the pump when it's on and to the room when it's off, so the checker drops at once |
| Bellows suction cup, 10 mm | 1 + spares | silicone, gives about 4 mm. It seals on a 35 mm checker and on a 19 mm die face |
| Brass hose barb, 4 mm, M5 thread | 2 | one in each end of the nut: the cup goes on one and the tube on the other |
| M5 coupling nut, 15 mm long | 1 | the body of the cup holder |
| Silicone tube, 3 mm inside, 5 mm outside | 1.5 m | soft enough not to fight the wrist |
| PTFE tape | a few turns | round both barbs' threads |
| 2-pin JST PH 2.0 lead | 1 | into the lamp socket |

If the socket can't carry both (`scripts/suction_test.py cycles 30` finds out):

| What | How many | Notes |
|---|---|---|
| USB relay, 1 channel, "LCUS-1" with a CH340 | 1 | `--vacuum relay:PORT` |
| 12 V 2 A supply and a DC socket with screw terminals | 1 | for the pump and valve, separate from the arm's |
| 1N4007 or 1N5819 diode | 2 | across the pump and across the valve |

And the fancy version, with a sensor that knows whether the cup has sealed. I don't need
it, because the camera checks every pick anyway, but the code is there
([wiring.md](wiring.md)):

| What | How many | Notes |
|---|---|---|
| Arduino Nano (or clone) | 1 | runs [firmware/vacuum](firmware/vacuum); USB to the computer |
| XGZP6847A vacuum sensor (−100 to 0 kPa, 0.5-4.5 V) | 1 | on a tee in the cup's line |
| IRLZ44N logic-level MOSFET, 100 Ω and 10 kΩ resistor, 1N5819 diode | 2 of each | one set for the pump, one for the valve |
| 12 V 2 A supply | 1 | separate from the arm's |

## Seeing

| What | How many | Notes |
|---|---|---|
| USB camera, 1080p or better | 1 | a phone works too, and so does a 5 MP module like the Waveshare OS05A20. Best is one where you can lock exposure, white balance and focus: exposure that changes between frames looks like a hand to the hand watcher |
| Overhead stand or desk arm | 1 | holds the camera looking straight down, about 750 mm up for a wide lens (80°) and a metre for a phone. `scripts/camera_check.py --watch` says where it has to go |
| Printed ArUco markers | 4 | `DICT_4X4_50` ids 0-3, 30 mm black squares with a white border, glued at the board's corners (`fiducials` in rig.yaml) |
| Printed ChArUco board | 1 | 7 × 5 squares of 30 mm with 22 mm markers, on something flat, for calibrating the camera |
| Desk lamp, diffuse | 1 | even light; hard shadows from a window move during a game |

## The game

| What | How many | Notes |
|---|---|---|
| Backgammon board, 37 mm points | 1 | anything close works once `board` in rig.yaml matches it |
| Flat-topped checkers, 35 mm × 11 mm | 30 | the cup needs a flat, smooth top: no engraving in the middle |
| Precision dice, 19 mm, flush pips | 2 + spares | white with black pips. The pips must be filled flush or the cup won't seal |
| Doubling cube, 25 mm | 1 | |
| Black self-adhesive felt | 1 sheet | floor of the dice tray |
| A sheet of 12 mm MDF bigger than everything | 1 | optional, but screwing the board stops and every printed part to one sheet means nothing drifts between games |

## Printed parts

All in [scad/](scad), rendered with `python scripts/make_parts.py`. PLA is fine. See
[README.md](README.md) for how to print and place them.

| Part | Size (mm) | Notes |
|---|---|---|
| `dice_tower` | 126 × 77 × 177 | upright, no supports |
| `dice_tray` | 128 × 128 × 42 | |
| `bearoff_tray` | 126 × 202 × 17 | mid grey |
| `dice_cradle` | 61 × 31 × 20 | |
| `cup_mount_m5` | 22 × 33 × 26 (with the placeholder jaw) | measure your gripper's fixed jaw first |

## Fasteners

| What | How many | Notes |
|---|---|---|
| M4 / No.8 wood screws, 16 mm | 4 | the tower's flange to the MDF |
| M3 grub screws, 6 mm | 2 | cup mount onto the jaw |
| Foam tape | a strip | under the pump, so the table doesn't buzz |
