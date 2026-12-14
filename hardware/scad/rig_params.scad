// Generated from configs/rig.yaml by scripts/make_parts.py. Don't edit this file:
// change the yaml and run the script again. Board frame, millimetres: origin at the
// near-left corner of the playing field, x to the right as the robot sees it, y away
// from the robot, z up from the playing surface.

field = [0, 0, 484, 380];  // playing field x0, y0, x1, y1
bar = [222, 262];  // bar x0, x1
checker_d = 35;
checker_t = 11;
die = 19;  // die edge
cube = 25;  // doubling cube edge
dice_tray = [40, -200, 160, -80];  // inside of the dice tray: x0, y0, x1, y1
tower_mouth = [80, -230, 165];  // where the arm lets go of a die: x, y, rim height
off_origin = [400, -95];  // robot's bear-off tray: centre of slot 0
off_pitch = [38, -38];  // slot spacing in x and y
off_cols = 3;
off_rows = 5;
cradle = [[320, -125], [350, -125]];  // the two dice pockets
cube_spots = [[242, 190], [242, 40], [242, 340]];  // centre, robot side, human side
human_off = [530, 170, 645, 365];  // where the human puts borne-off checkers
arm_base = [242, -70];  // the arm's base axis
shoulder_height = 176;  // shoulder pivot above the playing surface
park = [242, -40, 120];  // where the arm waits
cup_d = 15;  // suction cup
cup_travel = 12;  // spring plunger travel
tool_down = 186;  // cup tip below the wrist pitch axis, tool pointing down
tool_radial = 13.69;  // cup axis ahead of the wrist pitch axis
marker_size = 30;  // corner ArUco markers, black square
markers = [[-25, -25], [509, -25], [509, 405], [-25, 405]];  // marker centres, ids 0-3
