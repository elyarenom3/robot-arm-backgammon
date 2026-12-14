// Holds the spring-loaded suction cup on the arm's gripper. A sleeve slides over the
// gripper's fixed jaw and two M3 grub screws push the jaw against the sleeve's front
// wall, so the cup always ends up in the same place relative to the jaw. The cup sits
// ahead of the jaw (away from the arm's base when the tool points down), in the arm's
// own plane, so the tool is still just "so far ahead, so far down" from the wrist,
// which is all the kinematics know about.
//
// This is the one part that depends on the arm rather than on rig.yaml. The jaw
// numbers below are placeholders: measure your fixed jaw with calipers first. Once
// it's on, measure where the cup tip really is (pointing straight down: how far below
// the wrist pitch axis, how far ahead of it) and put those in configs/local.yaml as
// tool.down and tool.radial. The calibration mops up the last millimetre or two.
//
// Local frame: the jaw points down -z with its tip at z = 0, +x is ahead.
// Print it sleeve-opening up (as modelled), no supports.

include <common.scad>

// ---- measure these on your arm ----
jaw_t = 7;        // fixed jaw thickness, front to back
jaw_w = 24;       // fixed jaw width, side to side
grip_len = 24;    // how far the sleeve goes up the jaw (stop below the servo horn)
// ---- the cup ----
buffer_d = 8;     // thread of the spring buffer the cup screws onto (M8 is common)
nut_af = 13;      // its nut across flats
cup_ahead = 9;    // gap between the sleeve's front and the buffer nut

sw = 4;           // sleeve wall
floor_t = 3;      // the jaw tip bottoms out on this, which sets the height
block_t = 10;     // the plate the buffer goes through

axis_x = jaw_t / 2 + sw + cup_ahead + nut_af / 2;

module cup_mount() {
    ix = jaw_t + 2 * fit; iy = jaw_w + 2 * fit;
    ox = ix + 2 * sw; oy = iy + 2 * sw;
    difference() {
        union() {
            // sleeve, with a floor for the jaw tip
            translate([-ox / 2, -oy / 2, -floor_t]) cube([ox, oy, grip_len + floor_t]);
            // the plate the buffer passes through, reaching forward from the sleeve
            hull() {
                translate([-ox / 2, -oy / 2, -floor_t]) cube([ox, oy, block_t]);
                translate([axis_x, 0, -floor_t]) cylinder(h = block_t, d = nut_af + 2 * sw);
            }
            // a web under the plate's far end, so a hard landing doesn't bend it
            translate([ox / 2 - 1, -2, -floor_t]) cube([axis_x - ox / 2 + 1, 4, block_t + 6]);
        }
        translate([-ix / 2, -iy / 2, 0]) cube([ix, iy, grip_len + 1]);
        // buffer hole, and room for its nuts above and below the plate
        translate([axis_x, 0, -floor_t - 1]) cylinder(h = block_t + 2, d = buffer_d + fit);
        translate([axis_x, 0, -floor_t + block_t]) cylinder(h = 40, d = nut_af / cos(30) + 1, $fn = 6);
        // grub screws from the back, pushing the jaw forward: M3 tapped straight into
        // the plastic (2.5 mm pilot), or melt in heat-set inserts (4 mm hole)
        for (z = [grip_len * 0.35, grip_len * 0.75])
            translate([-ox / 2 - 1, 0, z]) rotate([0, 90, 0]) cylinder(h = sw + 2, d = 2.5);
    }
}

cup_mount();
echo(str("cup axis is ", axis_x, " mm ahead of the jaw's centre line"));
