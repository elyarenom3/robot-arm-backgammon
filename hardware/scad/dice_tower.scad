// The dice tower. The arm drops each die into the funnel at `tower_mouth`; it falls
// onto a baffle, off it onto a second one on the other side, onto a sloping floor,
// and out through the front into the dice tray. Two hits and a slide is plenty to
// make a roll random, and nobody can say the robot placed its dice.
//
// It prints upright in one piece without supports: every overhang inside is 45
// degrees or less, and the exit is a 70 mm bridge. The base has a flange so I can
// screw it down; a 190 mm tower that the arm brushes past should not wobble.

include <common.scad>

tw = 3;          // tower walls
inside_x = 70;   // across the baffles: room for a 28 mm gap past each one
inside_y = 46;   // front to back
funnel_h = 25;
exit_h = 32;     // a tumbling 19 mm die needs about 27
floor_back = 26; // the sloping floor: this high at the back, level with the felt at the front
flange = 15;

mx = tower_mouth[0];
my = tower_mouth[1];
rim = tower_mouth[2];
x0 = mx - inside_x / 2;
x1 = mx + inside_x / 2;
y0 = my - inside_y / 2;
y1 = my + inside_y / 2;
top = rim - funnel_h;
base = -board_surface;

// The tower stands against the back of the dice tray, its exit lined up with the gap
// in the tray's back wall, so these two have to agree with rig.yaml.
assert(abs((y1 + tw) - (dice_tray[1] - wall)) < 0.01,
       "tower_mouth y and dice_tray y0 don't put the tower against the tray");
assert(x0 >= dice_tray[0] && x1 <= dice_tray[2], "the tower's exit would miss the tray");

// A baffle across the whole depth, as an x-z polygon swept along y.
module across(points) {
    translate([0, y1, 0]) rotate([90, 0, 0]) linear_extrude(inside_y) polygon(points);
}

module dice_tower() {
    difference() {
        union() {
            box([x0 - tw, y0 - tw, base], [x1 + tw, y1 + tw, top]);
            // funnel: sides and back lean out at 45 degrees; the front stays upright, so
            // nothing hangs over the tray where the arm reaches down for a die
            hull() {
                box([x0 - tw, y0 - tw, top], [x1 + tw, y1 + tw, top + 0.01]);
                box([x0 - tw - funnel_h, y0 - tw - funnel_h, rim - 0.01], [x1 + tw + funnel_h, y1 + tw, rim]);
            }
            // flange on the sides and back, for screws
            box([x0 - tw - flange, y0 - tw - flange, base], [x1 + tw + flange, y1 + tw, base + 4]);
        }
        box([x0, y0, base - 1], [x1, y1, top + 0.01]);
        hull() {
            box([x0, y0, top], [x1, y1, top + 0.01]);
            box([x0 - funnel_h, y0 - funnel_h, rim], [x1 + funnel_h, y1, rim + 0.02]);
        }
        // the exit, the whole width of the inside
        box([x0, y1 - 1, 0], [x1, y1 + tw + 1, exit_h]);
        // screw holes in the flange (No.8 / M4 wood screws)
        for (p = [[x0 - tw - flange / 2, y0 - tw - flange / 2], [x1 + tw + flange / 2, y0 - tw - flange / 2],
                  [x0 - tw - flange / 2, y1 - 8], [x1 + tw + flange / 2, y1 - 8]])
            translate([p[0], p[1], base - 1]) cylinder(h = 10, d = 4.5);
    }
    // sloping floor: solid underneath, so it prints and nothing gets stuck below it
    translate([x0, 0, 0]) rotate([90, 0, 90]) linear_extrude(inside_x)
        polygon([[y0, base], [y1, base], [y1, 0], [y0, floor_back]]);
    // upper baffle, on the left wall: top face at 45 degrees, underside 45 degrees back
    // to the wall so it prints without support
    across([[x0, 130], [x1 - 28, 130 - (inside_x - 28)], [x0, 130 - 2 * (inside_x - 28)]]);
    // lower baffle, on the right wall: solid down to the floor. Its top runs parallel
    // to the upper baffle's underside, 29 mm apart square to both, so a die sliding
    // down it can't wedge.
    across([[x1, 75], [x0 + 32, 75 - (inside_x - 32)], [x0 + 32, base], [x1, base]]);
}

dice_tower();
