# Hardware

Everything that isn't the arm or the board: the bits I print, the suction, and how it
all goes together on the table.

- [BOM.md](BOM.md): what to buy
- [wiring.md](wiring.md): what plugs in where, and the air lines
- [firmware/vacuum](firmware/vacuum): an Arduino sketch, only for the version with a pressure sensor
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
| `dice_cradle` | Two pockets at known places. The arm calibration visits them, because a die face leaves the cup only a few millimetres of slack. |
| `cup_mount_m5` | Holds the suction cup on the outside of the gripper's fixed jaw. |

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

A few numbers depend on your setup rather than on the config:

- `board_surface` in `scad/common.scad`: how far the board's playing surface sits
  above the table. Every part puts its floor level with the playing surface, because
  that's where the code thinks dice and borne-off checkers rest. Measure from the
  table to the felt.
- The jaw and nut sizes at the top of `scad/cup_mount_m5.scad`. The jaw ones are
  placeholders. Measure your gripper's fixed jaw with calipers and change them before
  printing.

### Putting it down

Every position in the layout is in millimetres from the near-left corner of the
playing field (near = the robot's side), x to the right as the robot sees it, y away
from it. I screw everything (board stops, riser, tower, trays) to one sheet of MDF so
nothing drifts between games. Within a few millimetres is fine for the trays; the
calibration (`robotgammon rig arm`) visits the cradle and the dice tray, and the robot
finds dice with the camera wherever they land.

The doubling cube starts in the middle of the bar and goes to its owner's end of it
(`fixtures.cube`, and `cube_size` if yours isn't 25 mm). When the robot hits you it puts
your checker on your half of the bar, clear of the cube. When you hit the robot, leave its
checker anywhere on the bar that's clear of the cube. It'll find it.

The tower sits tight against the back of the dice tray, its exit lined up with the
gap in the tray's wall.

## The hand

The gripper has a jaw that moves and one that doesn't. The cup goes on the one that
doesn't, on its outer face, where the moving jaw never touches. The moving jaw stays
shut while the cup works.

The cup stack is a coupling nut with a barb in each end: cup on the bottom one, tube on
the top one, tape on both threads. It sits in the clip (`cup_mount_m5`), and the clip
slides up the jaw from its tip until the tip touches the clip's floor, open side towards
the moving jaw. Two M3 grub screws through the side hold it. A lump of epoxy putty does
the same job if you don't have a printer. Either way the cup's lip should end up 15 to
20 mm past the jaw tips, so that it's clearly the lowest thing on the gripper.

The pump and the valve sit on the table behind the arm's base, the pump on foam tape.
The tube runs up the arm with a loose loop at every joint and a big one at the base.

**The quarter turn.** With the wrist the way it starts up, the jaws open sideways, and a
cup on the outside of one of them is about 15 mm to one side of the arm's plane. The arm
can't aim something that's off to one side. So the robot plays with the wrist turned a
quarter turn (`tool.roll_deg: 90`), which puts the cup in line with the arm, on the far
side of the gripper from the base. That's also where it reaches furthest. When you fit
the tube, leave enough slack for that turn.

### Setting it up

```bash
python scripts/suction_test.py on                             # does it suck? Enter switches it off
python scripts/suction_test.py cycles 30                      # can the arm's socket carry it?
python scripts/measure_tool.py --write configs/local.yaml     # where is the cup?
python scripts/jog.py                                         # drive it about, try some picks
robotgammon rig settings                                      # do my numbers make sense together?
```

`measure_tool.py` is the one that matters. The motors go off (the arm folds itself up
first, so mind your fingers) and you touch one dot on a sheet of paper with the cup six
ways: four tilts, and two with the gripper twisted. Only one position of the cup on the
gripper fits all six, and that's what goes into `configs/local.yaml`, as `tool.down`
(below the wrist's tilt axis), `tool.radial` (to the base's side of it, so a minus means
away from the base) and `tool.roll_deg`. Expect about 190, about 0 and about 90. If the
six don't agree it says which one was off and writes nothing.

`jog.py` gives you two more. `feel` lowers the cup half a millimetre at a time: where a
sheet of paper starts to drag is the board's height (`arm_mount.shoulder_height`, without
the minus sign), and how much further it goes until the folds are flat is
`tool.compliance`. `heights.pick_press` is half of that and `heights.place_clearance` is
minus half.

`rig settings` then checks the lot: whether the arm can reach everywhere, how far it has
to lean for the far corners, and whether anything changed since the last calibration. The
other `rig` commands ask it too, and won't move the arm if something can't be right.

**The far corners.** The arm can't point straight down at points 13 and 24, so the cup
arrives leaning, 34 degrees at the very worst. The folds should take that up, but it's the
hardest pick on the board, so try it: `rig settings` prints the line to type into
`jog.py`. If it won't seal, `lean = 12` in `cup_mount_m5.scad` tips the cup outwards a
bit, which shares the lean between near and far (22 degrees at worst). Put the same number
in `tool.cup_lean_deg`.

## The markers and the calibration board

```bash
robotgammon rig sheets --out sheets/
```

writes `markers.svg` (the four corner markers) and `charuco.svg` (the board for
calibrating the camera), at true size. Print them at 100%, not "fit to page", and
check the 50 mm ruler on each sheet with a real ruler before you cut anything out.
