// Shared settings for the printed parts. The positions come from rig_params.scad
// (generated from configs/rig.yaml); the things below are about my table and my
// printer, so measure yours and change them here.

include <rig_params.scad>

// How far the board's playing surface sits above whatever the trays stand on. Every
// part puts its floor at the playing surface (z = 0), because that's where the code
// thinks dice and borne-off checkers rest. Measure from the table to the felt.
board_surface = 12;

felt = 2;        // self-adhesive felt in the dice tray (dice bounce less, read better)
wall = 4;        // walls of the trays
tray_wall_h = 30;  // dice tray walls, above the playing surface
fit = 0.4;       // clearance where parts slot together or around a die
$fn = 64;

// A box from p0 to p1 (two corners), because everything here is placed in the board
// frame and that's easier to read than translate + cube.
module box(p0, p1) {
    translate(p0) cube([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]);
}

// Rounded-corner slab in the xy plane.
module slab(x0, y0, x1, y1, z0, z1, r = 3) {
    translate([0, 0, z0]) linear_extrude(z1 - z0)
        offset(r) offset(-r) polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
}
