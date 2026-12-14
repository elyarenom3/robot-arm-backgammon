// The dice tower. The arm drops each die into the funnel at `tower_mouth`; it falls
// onto a baffle, off it onto one on the other side, onto a third, then onto a
// sloping floor and out through the front into the dice tray. Three hits and a slide
// make a roll as random as a cup, and nobody can say the robot placed its dice.
//
// It prints upright in one piece without supports: the baffles' tops slope at 30
// degrees and their undersides run back to the wall at 45, and the exit is a 70 mm
// bridge. The base has a flange so I can screw it down; a 190 mm tower that the arm
// brushes past should not wobble.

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

// A baffle on one wall: top sloping down and away from the wall at 30 degrees,
// underside back to the wall at 45 so it prints without support.
module baffle(left, top_z, reach = 42) {
    w = left ? x0 : x1;
    d = left ? reach : -reach;
    across([[w, top_z], [w + d, top_z - reach * tan(30)], [w, top_z - reach * tan(30) - reach]]);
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
    // Three baffles, alternating sides, each covering 42 of the 70 mm so a die always
    // hits one and always has a 28 mm gap to fall through past it. Nowhere are two
    // baffles closer than 28 mm (a 19 mm die's diagonal is 27), so a tumbling die
    // can't wedge between them.
    baffle(left = true, top_z = 136);
    baffle(left = false, top_z = 81);
    // the last one is solid down to the floor, so nothing gets stuck under it
    across([[x0, 29], [x0 + 38, 29 - 38 * tan(30)], [x0 + 38, base], [x0, base]]);
}

dice_tower();
