# What the arm reports about itself (the firmware's T:105 reply).
std_msgs/Header header
ToolPose tool         # where the firmware thinks the tip is: forward kinematics of its encoders
float64[6] joints     # base, shoulder, elbow, wrist, roll, gripper (rad)
float64[] loads       # servo loads in the firmware's units, same order
float64 voltage
uint32 applied_seq    # seq of the last command the driver has passed on to the arm
