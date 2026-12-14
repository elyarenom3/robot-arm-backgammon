# Something the human did on the side screen, by voice or with a button:
# done, double, take, drop, resign, undo, help, pause, resume, answer.
std_msgs/Header header
string kind
string json   # extra data, e.g. {"value": "53"} to answer "what do the dice say?"
