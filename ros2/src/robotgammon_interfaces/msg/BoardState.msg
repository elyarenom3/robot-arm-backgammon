# The game as the robot believes it is right now.
std_msgs/Header header
string phase
string robot_color      # white or black
string turn             # white, black or empty
int8[25] white          # each side from its own point of view: [0..23] = points 1..24, [24] = bar
int8[25] black
uint8[] dice
uint16 cube_value
string cube_owner       # white, black or empty (centred)
uint16 match_length     # 0 = money game
uint16[2] score         # white, black
string game_json        # the whole game (robotgammon.core.snapshot) for nodes that carry on from it
