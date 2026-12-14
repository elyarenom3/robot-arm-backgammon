// The walled tray the dice land in. The camera reads them here and the arm picks them
// up from here, so the inside matches `dice_tray` in the rig config exactly, and the
// felt on its floor ends level with the playing surface.
//
// The back wall (the robot's side) is open where the dice tower stands, so dice come
// straight out of the tower onto the felt. Print it flat side down, no supports.

include <common.scad>

module dice_tray() {
    x0 = dice_tray[0]; y0 = dice_tray[1]; x1 = dice_tray[2]; y1 = dice_tray[3];
    mx = tower_mouth[0];
    difference() {
        slab(x0 - wall, y0 - wall, x1 + wall, y1 + wall, -board_surface, tray_wall_h);
        // the inside, down to the felt
        box([x0, y0, -felt], [x1, y1, tray_wall_h + 1]);
        // the tower's mouth in the back wall: 70 mm wide, as tall as the walls
        box([mx - 35, y0 - wall - 1, -felt], [mx + 35, y0 + 1, tray_wall_h + 1]);
        // finger scoops on the sides, for when I fish a die out by hand
        for (x = [x0 - wall - 1, x1 - 1])
            translate([x, (y0 + y1) / 2, tray_wall_h])
                rotate([0, 90, 0]) cylinder(h = wall + 2, r = 18);
    }
}

dice_tray();
