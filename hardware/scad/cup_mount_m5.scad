// Clips the suction cup to the outside of the gripper's fixed jaw.
//
// The cup stack is an M5 coupling nut with a brass hose barb screwed into each end: the
// cup pushes onto the bottom one, the tube onto the top one. The nut drops into the hex
// pocket from above, and the bottom barb, screwed up through the hole in the pocket's
// floor, clamps it there. The clip itself is a U that slides up the jaw from its tip. It's
// open on the side the moving jaw closes on, so nothing gets in the way of that. Two M3
// grub screws through one side wall press the jaw against the other.
//
// Measure your own jaw and nut before printing; everything else follows from them. Where
// the cup's lip ends up doesn't have to be exact, because scripts/measure_tool.py finds
// out. It should be 15 to 20 mm past the jaw tips.
//
// Local frame: the jaw points down -z with its tip at z = 0. Its inner face (the one the
// moving jaw touches) is x = 0 and its outer face is x = jaw_t.
// Print it as modelled, opening up, no supports: 0.2 mm layers, 4 walls, 40% infill.

include <common.scad>

// ---- measure these on your gripper ----
jaw_t = 7;        // fixed jaw thickness, inner face to outer face
jaw_w = 24;       // fixed jaw width
grip_len = 24;    // how far up the jaw stays straight, with nothing moving nearby
// ---- and these on your nut ----
nut_af = 8;       // across the flats
nut_len = 15;
// ---- if you like ----
lean = 0;         // degrees the cup leans outwards, away from the jaws (tool.cup_lean_deg)

sw = 4;           // walls: thick enough for the grub screws to cut a thread in
floor_t = 2;      // the jaw tip sits on this, and the bottom barb's thread has to reach through it
back = 0.8;       // how far the sides stop short of the jaw's inner face
snug = 0.3;       // gap round the nut
pocket_d = (nut_af + snug) / cos(30);  // across the corners
block_d = pocket_d + 2 * 3;
hex_d = 12;       // room for the bottom barb's own hexagon

out_x = jaw_t + fit + sw;                                    // outside of the U
axis_x = out_x - 1 + pocket_d / 2 + (nut_len + 2) * sin(lean);  // the nut's axis, at the bottom
axis_z = -floor_t + block_d / 2 * sin(lean);

// things along the nut's axis: z = 0 is the underside of the pocket's floor
module on_axis() {
    translate([axis_x, 0, axis_z]) rotate([0, -lean, 0]) children();
}

module cup_mount_m5() {
    iy = jaw_w + 2 * fit;
    oy = iy + 2 * sw;
    difference() {
        union() {
            translate([back, -oy / 2, -floor_t]) cube([out_x - back, oy, grip_len + floor_t]);
            // the block round the nut, blended into the outer wall and flat on the bed
            hull() {
                on_axis() cylinder(h = floor_t + nut_len, d = block_d);
                translate([axis_x, 0, -floor_t]) cylinder(h = 1, d = block_d);
                translate([out_x - sw, -block_d / 2, -floor_t]) cube([sw, block_d, floor_t + nut_len + 4]);
            }
        }
        // the jaw
        translate([-1, -iy / 2, 0]) cube([jaw_t + fit + 1, iy, grip_len + 1]);
        // the nut, the bottom barb's thread, and a flat for its hexagon to pull against
        on_axis() {
            translate([0, 0, floor_t]) cylinder(h = nut_len + 30, d = pocket_d, $fn = 6);
            translate([0, 0, -1]) cylinder(h = floor_t + 2, d = 5 + fit);
            translate([0, 0, -20]) cylinder(h = 20, d = hex_d);
        }
        // grub screws: 2.5 mm pilots, so an M3 cuts its own thread
        for (z = [grip_len * 0.3, grip_len * 0.75])
            translate([jaw_t / 2 + back / 2, -oy / 2 - 1, z]) rotate([-90, 0, 0]) cylinder(h = sw + 2, d = 2.5);
    }
}

cup_mount_m5();
echo(str("the cup's axis is ", axis_x - jaw_t, " mm out from the jaw's outer face"));
