# Hardware

Everything that isn't the arm or the board: the bits I print, the suction, and how it
all goes together on the table.

- [BOM.md](BOM.md): what to buy
- [wiring.md](wiring.md): the vacuum controller and the air lines
- [firmware/vacuum](firmware/vacuum): the Arduino sketch for the vacuum controller
- [scad/](scad): the printed parts, in OpenSCAD

![Everything in place, seen from above](layout.png)

That's the table as the camera sees it, drawn by `scad/layout.scad` from the same
numbers the code uses: the board with its four corner markers, the arm's base
(the grey circle), the dice tray with the tower behind it, the dice cradle, the
robot's bear-off tray, and the patch where you put your own borne-off checkers.

## The printed parts

| Part | What it's for |
|---|---|
| `dice_tower` | The arm drops a die in the top; it hits three baffles and a sloping floor and comes out into the tray. Nobody can say the robot placed its dice. |
| `dice_tray` | Walled, lined with black felt, 120 mm square inside. The camera reads the dice here and the arm picks them up from here. The felt is dark because the dice reader looks for each die as a bright square on a dark floor, then reads the dark pips inside it: white dice with black pips on black felt. |
| `bearoff_tray` | One spot for each of the robot's 15 borne-off checkers, so they never stack and the camera can count them. |
| `dice_cradle` | Two pockets at known places. The arm calibration visits them, because a die face leaves the cup only a couple of millimetres of slack. |
| `cup_mount` | Holds the spring-loaded suction cup on the gripper's fixed jaw. |

Every part except the cup mount takes its position and size from `configs/rig.yaml`,
through `scad/rig_params.scad`, which is generated. So if you change the rig config,
regenerate it and the parts follow:

```bash
python scripts/make_parts.py              # params, an overlap check, and STLs in parts/
python scripts/make_parts.py --no-stl     # just the params and the check
```

The check makes sure no part overlaps another or covers a corner marker (a tray
sitting on a marker means the camera can't find the board). The test suite runs it
too, and fails if `rig_params.scad` has fallen behind the yaml.

### Printing

PLA, 0.2 mm layers, 3 walls, 15% infill. None of them need supports: the tower
prints upright, with every overhang inside it at 45 degrees or less and a 70 mm
bridge over the exit. The bear-off tray is 202 mm long, so it wants a 220 mm bed.
Print it in mid grey; the checker detector wants both colours of checker to stand
out against it.

### Before you print

Two numbers depend on your setup rather than on the config:

- `board_surface` in `scad/common.scad`: how far the board's playing surface sits
  above the table. Every part puts its floor level with the playing surface, because
  that's where the code thinks dice and borne-off checkers rest. Measure from the
  table to the felt.
- The jaw sizes at the top of `scad/cup_mount.scad`. Those are placeholders. Measure
  your gripper's fixed jaw with calipers and change them before printing.

### Putting it down

Every position in the layout is in millimetres from the near-left corner of the
playing field (near = the robot's side), x to the right as the robot sees it, y away
from it. I screw everything (board stops, riser, tower, trays) to one sheet of MDF so
nothing drifts between games. Within a few millimetres is fine for the trays; the
calibration (`robotgammon rig arm`) visits the cradle and the dice tray, and the robot
finds dice with the camera wherever they land.

The tower sits tight against the back of the dice tray, its exit lined up with the
gap in the tray's wall.

## The cup mount

This is the one part that depends on the arm rather than on the config, and it's the
part I'm least sure of until it's on a real gripper. Once it's on:

1. with the tool pointing straight down (wrist pitch 90 degrees, the way it picks),
   measure how far the cup tip is below the wrist pitch axis, and how far ahead of it
2. put those in `configs/local.yaml` as `tool.down` and `tool.radial`

The calibration mops up the last millimetre or two, but it can't fix a tool that's
20 mm off.

## The markers and the calibration board

```bash
robotgammon rig sheets --out sheets/
```

writes `markers.svg` (the four corner markers) and `charuco.svg` (the board for
calibrating the camera), at true size. Print them at 100%, not "fit to page", and
check the 50 mm ruler on each sheet with a real ruler before you cut anything out.
