// Two square pockets that hold the dice at known spots. The arm calibration visits
// them (a die face leaves the 15 mm cup only a couple of millimetres of slack, so
// I want the error model fitted there), and they're where a scripted or learned dice
// skill can start from. Pocket floors are level with the playing surface.

include <common.scad>

depth = 8;       // deep enough to hold a die, shallow enough that the camera sees its top
chamfer = 3;     // lead-in, so a die dropped a little off centre settles in
side = 5;        // material round the pockets

module pocket(c) {
    s = die + 2 * fit + 0.7;
    translate([c[0], c[1], 0]) {
        translate([-s / 2, -s / 2, 0]) cube([s, s, depth + 1]);
        translate([0, 0, depth - chamfer]) hull() {
            linear_extrude(0.01) square(s, center = true);
            translate([0, 0, chamfer + 0.01]) linear_extrude(0.01) square(s + 2 * chamfer, center = true);
        }
    }
}

module dice_cradle() {
    a = cradle[0]; b = cradle[1];
    s = die + 2 * fit + 0.7;
    difference() {
        slab(min(a[0], b[0]) - s / 2 - side, min(a[1], b[1]) - s / 2 - side,
             max(a[0], b[0]) + s / 2 + side, max(a[1], b[1]) + s / 2 + side, -board_surface, depth);
        pocket(a);
        pocket(b);
    }
}

dice_cradle();
