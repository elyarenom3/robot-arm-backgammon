"""RoArm-M3 JSON commands.

The arm's ESP32 takes one JSON object per line over USB serial (115200 baud stock, or
1 Mbps on reflashed firmware) or as http://<ip>/js?json=<command>. The commands I use:

    {"T":100}                                    go to the power-on pose
    {"T":102,"base":..,"shoulder":..,"elbow":..,"wrist":..,"roll":..,"hand":..,"spd":0,"acc":10}
                                                 all joints (rad); spd in steps/s, 0 = max
    {"T":104,"x":..,"y":..,"z":..,"t":..,"r":..,"g":..,"spd":0.25}
                                                 blocking, firmware-smoothed Cartesian move
    {"T":1041,"x":..,"y":..,"z":..,"t":..,"r":..,"g":..}
                                                 immediate Cartesian target, no smoothing
    {"T":105}                                    feedback, answered by {"T":1051,...}
    {"T":106,"cmd":..,"spd":0,"acc":0}           the jaw alone (rad)
    {"T":108,"joint":n,"p":..,"i":..}            joint PID (1 base .. 6 gripper), RAM only
    {"T":109}                                    reset PIDs to the defaults (P=16, I=0)
    {"T":114,"led":0..255}                       the 12 V lamp socket, as a duty cycle
    {"T":210,"cmd":0|1}                          torque off (limp) / on. Off isn't just off: the
                                                 firmware folds the arm back to its resting pose
                                                 first (several seconds, deaf to everything else),
                                                 then lets go

x, y, z are mm in the firmware frame, t is the tool pitch in the world frame (pi/2 =
straight down), r the wrist roll and g the gripper (1.08 open .. 3.14 closed).

I stream my own small T:1041 steps instead of using T:104: T:104 starts from the
firmware's stored pose, which every T:105 read overwrites with the sagged measured
pose, so the first step of a T:104 dips by the sag.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


def cmd_home() -> dict:
    return {"T": 100}


def cmd_joints(base, shoulder, elbow, wrist, roll, hand, spd: int = 0, acc: int = 10) -> dict:
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"T": 102, "base": r(base), "shoulder": r(shoulder), "elbow": r(elbow), "wrist": r(wrist),
            "roll": r(roll), "hand": r(hand), "spd": int(spd), "acc": int(acc)}


def cmd_xyzt(x, y, z, t, r=0.0, g=3.14, spd: float | None = None) -> dict:
    """T:1041 (immediate) or, with spd, T:104 (blocking and smoothed)."""
    out = {"T": 1041 if spd is None else 104, "x": round(float(x), 2), "y": round(float(y), 2),
           "z": round(float(z), 2), "t": round(float(t), 4), "r": round(float(r), 4), "g": round(float(g), 4)}
    if spd is not None:
        out["spd"] = float(spd)
    return out


def cmd_feedback() -> dict:
    return {"T": 105}


def cmd_jaw(rad: float, spd: int = 0, acc: int = 0) -> dict:
    return {"T": 106, "cmd": round(float(rad), 4), "spd": int(spd), "acc": int(acc)}


def cmd_lamp(duty: int) -> dict:
    return {"T": 114, "led": max(0, min(255, int(duty)))}


def cmd_pid(joint: int, p: int, i: int = 0) -> dict:
    return {"T": 108, "joint": int(joint), "p": int(p), "i": int(i)}


def cmd_reset_pid() -> dict:
    return {"T": 109}


def cmd_torque(on: bool) -> dict:
    return {"T": 210, "cmd": 1 if on else 0}


def encode(cmd: dict) -> bytes:
    return (json.dumps(cmd, separators=(",", ":")) + "\n").encode()


@dataclass
class Feedback:
    """Parsed T:1051 reply."""

    x: float
    y: float
    z: float
    pitch: float
    joints: tuple[float, float, float, float, float, float]  # base, shoulder, elbow, wrist, roll, gripper
    loads: tuple[float, ...] = ()
    voltage: float = 0.0
    raw: dict = field(default_factory=dict)

    @staticmethod
    def parse(msg: dict) -> Feedback:
        joints = tuple(float(msg.get(k, 0.0)) for k in ("b", "s", "e", "t", "r", "g"))
        loads = tuple(float(msg[k]) for k in ("tB", "tS", "tE", "tT", "tR", "tG") if k in msg)
        return Feedback(
            float(msg.get("x", 0.0)), float(msg.get("y", 0.0)), float(msg.get("z", 0.0)),
            float(msg.get("tit", 0.0)), joints, loads, float(msg.get("v", 0.0)) / 100.0, msg,
        )

    @property
    def load(self) -> dict[str, float]:
        names = ("base", "shoulder", "elbow", "wrist", "roll", "gripper")
        return dict(zip(names, self.loads))
