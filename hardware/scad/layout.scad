// Everything in place, seen from the camera: the board, its markers, the arm's base
// and all the printed parts, straight from rig.yaml. Not a part to print; it's for
// checking that nothing sits on a marker or in the arm's way, and for measuring
// where to screw things down (all positions are from the near-left field corner).
//
//   openscad -o layout.png --camera=242,130,0,0,0,0,1400 --projection=o layout.scad

use <dice_tower.scad>
use <dice_tray.scad>
use <bearoff_tray.scad>
use <dice_cradle.scad>
include <common.scad>

arm_base_d = 120;   // footprint of the arm's base on its riser, near enough

// the board: playing field, bar and points, flat at z = 0
color("darkgreen") translate([0, 0, -1]) cube([field[2], field[3], 1]);
color("saddlebrown") translate([bar[0], 0, -0.5]) cube([bar[1] - bar[0], field[3], 1]);
for (i = [0 : 11]) {
    x = i < 6 ? i * checker_d * 0 + i * (bar[0] / 6) : bar[1] + (i - 6) * ((field[2] - bar[1]) / 6);
    w = bar[0] / 6;
    color(i % 2 ? "ivory" : "firebrick") {
        translate([0, 0, -0.4]) linear_extrude(0.5) polygon([[x, 0], [x + w, 0], [x + w / 2, field[3] * 0.45]]);
        translate([0, 0, -0.4]) linear_extrude(0.5)
            polygon([[x, field[3]], [x + w, field[3]], [x + w / 2, field[3] * 0.55]]);
    }
}
// markers, white border included
for (m = markers) {
    color("white") translate([m[0] - marker_size / 2 - 6, m[1] - marker_size / 2 - 6, 0])
        cube([marker_size + 12, marker_size + 12, 0.5]);
    color("black") translate([m[0] - marker_size / 2, m[1] - marker_size / 2, 0.5])
        cube([marker_size, marker_size, 0.5]);
}
// the arm's base and the human's bear-off area
color("dimgray") translate([arm_base[0], arm_base[1], 0]) cylinder(h = 30, d = arm_base_d);
color("tan", 0.5) translate([human_off[0], human_off[1], 0])
    cube([human_off[2] - human_off[0], human_off[3] - human_off[1], 0.5]);
// the printed parts
color("gold") dice_tower();
color("lightgray") dice_tray();
color("slategray") bearoff_tray();
color("orange") dice_cradle();
