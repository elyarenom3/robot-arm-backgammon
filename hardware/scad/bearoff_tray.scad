// Where the robot puts its borne-off checkers: one slot per checker, 15 of them, so
// they never stack and the camera can count them. At 38 mm pitch there's no room for
// proper pockets round 35 mm checkers, and the arm puts them within a millimetre or
// two anyway, so each slot is a shallow engraved ring (to look tidy, and so I can
// see at a glance if the arm has drifted) on a flat floor level with the playing surface.
//
// It's 126 x 202 mm, which fits a 220 mm bed. Print it in mid grey: the checker
// detector wants both colours of checker to stand out against it.

include <common.scad>

rim = 6;
rim_h = 5;
ring = 0.8;     // engraved line width
ring_depth = 0.6;

function slot(k) = [off_origin[0] + (k % off_cols) * off_pitch[0],
                    off_origin[1] + floor(k / off_cols) * off_pitch[1]];

module bearoff_tray() {
    px = abs(off_pitch[0]); py = abs(off_pitch[1]);
    xs = [off_origin[0], off_origin[0] + (off_cols - 1) * off_pitch[0]];
    ys = [off_origin[1], off_origin[1] + (off_rows - 1) * off_pitch[1]];
    x0 = min(xs) - px / 2; x1 = max(xs) + px / 2;
    y0 = min(ys) - py / 2; y1 = max(ys) + py / 2;
    difference() {
        slab(x0 - rim, y0 - rim, x1 + rim, y1 + rim, -board_surface, rim_h);
        box([x0, y0, 0], [x1, y1, rim_h + 1]);
        for (k = [0 : off_cols * off_rows - 1])
            translate([slot(k)[0], slot(k)[1], -ring_depth]) difference() {
                cylinder(h = 1, d = checker_d + 1 + ring);
                translate([0, 0, -0.5]) cylinder(h = 2, d = checker_d + 1 - ring);
            }
        // slot 0 gets a dot, so the tray can't go down the wrong way round
        translate([slot(0)[0], slot(0)[1], -ring_depth]) cylinder(h = 1, d = 4);
    }
}

bearoff_tray();
