# Parts list

Everything the robot is made of, apart from the computer it runs on. The arm is
nearly all of the cost; everything else is small parts.

## The arm

| What | How many | Notes |
|---|---|---|
| Waveshare RoArm-M3 (S or Pro) | 1 | comes with its own 12 V supply and USB cable |
| Riser for the arm | 1 | 50 mm of MDF or plywood, screwed to the arm's base and clamped to the table. Its height plus the arm's own 126 mm is `arm_mount.shoulder_height` |
| G-clamps | 2 | the arm must not move relative to the board, ever |

## Suction

| What | How many | Notes |
|---|---|---|
| 12 V mini diaphragm vacuum pump | 1 | the small ones sold for blood-pressure cuffs and pick-and-place, about −60 kPa |
| 12 V 3-way mini solenoid valve, normally closed | 1 | vents the cup line so the checker drops at once |
| Bellows suction cup, 15 mm | 1 + spares | silicone, 1.5 folds; it seals on a 35 mm checker and on a 19 mm die face |
| Spring buffer for the cup, M8 thread, 10-15 mm stroke | 1 | the cup screws on the bottom, the hose pushes on the top |
| Silicone tube, 4 mm inside | 1.5 m | soft enough not to fight the wrist |
| Hose tees | 2 | one for the valve, one for the sensor |
| XGZP6847A vacuum sensor (−100 to 0 kPa, 0.5-4.5 V) | 1 | tells the robot whether it actually picked something up |

## Electronics

| What | How many | Notes |
|---|---|---|
| Arduino Nano (or clone) | 1 | runs [firmware/vacuum](firmware/vacuum); USB to the computer |
| IRLZ44N logic-level MOSFET | 2 | pump and valve |
| 1N5819 Schottky diode | 2 | across the pump and the valve |
| 100 Ω resistor | 2 | MOSFET gates |
| 10 kΩ resistor | 2 | gate pull-downs |
| 12 V 2 A supply | 1 | for the pump and valve, separate from the arm's |
| Stripboard, wire, a DC barrel socket | | see [wiring.md](wiring.md) |

## Seeing

| What | How many | Notes |
|---|---|---|
| USB webcam, 1080p, wide angle | 1 | one where you can lock exposure, white balance and focus. Auto-exposure changing between frames looks like a hand to the hand watcher |
| Overhead stand or desk arm | 1 | holds the camera about 750 mm up, roughly over the middle of the board, looking straight down |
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
| `cup_mount` | 41 × 33 × 27 (with the placeholder jaw) | measure your gripper's jaw first |

## Fasteners

| What | How many | Notes |
|---|---|---|
| M4 / No.8 wood screws, 16 mm | 4 | the tower's flange to the MDF |
| M3 grub screws, 6 mm | 2 | cup mount onto the jaw |
| M8 nuts | 2 | usually come with the spring buffer |
