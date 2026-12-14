# A tool-tip target (or reading) in the arm's own frame, the one its firmware uses:
# origin on the base axis at shoulder height, x forward, z up. Metres and radians;
# the driver converts to the firmware's millimetres.
std_msgs/Header header
float64 x
float64 y
float64 z
float64 pitch     # tool pitch, as the firmware defines it
float64 roll
float64 gripper   # NaN leaves the gripper joint where it is
uint32 seq        # commands are numbered so a client can wait until the driver has applied them
