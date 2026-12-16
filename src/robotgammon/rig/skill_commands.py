"""The learned dice skill on the real rig.

    rig record-dice   teleoperated demonstrations (leader arm, or by hand) -> LeRobot dataset
    rig dice-skill    N trials of a policy behind the gate, with both success rates
    rig play --dice-policy PATH --record DIR   use it in games, and keep every game as data

None of this is needed to play. It needs LeRobot (`pip install -e '.[learning]'`).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from .live import build_live_rig


def _cfg(args):
    from .commands import _cfg as cfg

    return cfg(args)


CUP_IN_THE_WAY = ("note: with the suction cup on, the jaw can't get round a die (the cup hangs 15 to 20 mm past its tips). "
                  "Take the cup off for this, or expect suction to do all the rolling")


def _size(text: str) -> tuple[int, int]:
    h, w = (int(v) for v in text.lower().split("x"))
    return h, w


def _set_on_enter(event: threading.Event) -> None:
    input()
    event.set()


def _dice_xy(rig) -> list:
    return [d.xy for d in rig.perception.dice(rig.table.capture()).dice]


def _wait_for_dice(rig, n: int = 1, timeout: float = 10.0) -> list:
    """Until at least n dice have sat still in the tray for two looks running."""
    t0, last = time.monotonic(), None
    while time.monotonic() - t0 < timeout:
        xy = _dice_xy(rig)
        if len(xy) >= n and last is not None and len(last) == len(xy) and all(
                min(np.linalg.norm(np.subtract(a, b)) for b in last) < 2.0 for a in xy):
            return xy
        last = xy
        time.sleep(0.3)
    return _dice_xy(rig)


def make_gated_roller(rig, policy_spec: str, size=(240, 320), device: str = "cpu", recorder=None, locate=None):
    """GatedDiceRoller for the live rig: the camera streams, the policy sees the dice
    corner of each new frame."""
    from ..arm.driver import RoArmM3
    from ..learning import GatedDiceRoller, ScriptedJawPolicy
    from ..learning.recorder import DiceView

    if isinstance(rig.driver, RoArmM3):
        print(CUP_IN_THE_WAY)
    rig.table.start_stream()
    view = DiceView(rig.perception.cam, rig.geom, size=size)
    if policy_spec == "scripted":
        policy = ScriptedJawPolicy(rig.geom, die_size=float(rig.geom.fixtures["die_size"]))
    else:
        from ..learning.policy import LeRobotPolicy

        policy = LeRobotPolicy(policy_spec, device=device)
    lcfg = rig.cfg.get("learning", {}) or {}
    return GatedDiceRoller(
        rig.manip, policy, frames=lambda: {"observation.images.overhead": view(rig.table.latest())},
        locate=locate or (lambda: _dice_xy(rig)), recorder=recorder,
        grasp_timeout=float(lcfg.get("grasp_timeout", 8.0)), load_min=lcfg.get("gripper_load_min"),
        grip_margin=float(lcfg.get("grip_margin", 0.12)))


# ---------------------------------------------------------------------- trials
def rig_dice_skill(args: argparse.Namespace) -> int:
    from ..learning.recorder import LeRobotRecorder
    from ..learning.skill import summary_text

    cfg = _cfg(args)
    rig = build_live_rig(cfg, args.arm, args.vacuum, Path(args.calib))
    rec = None
    if args.record:
        rec = LeRobotRecorder(root=args.record, repo_id=args.repo_id, images={"overhead": _size(args.size)})
    roller = make_gated_roller(rig, args.policy, _size(args.size), args.device, rec)
    try:
        print("Put both dice in the tray and press enter. Ctrl-C stops early.")
        input()
        while len(roller.attempts) < args.trials:
            xy = _wait_for_dice(rig)
            if not xy:
                print("I can't see a die in the tray. Put one there and press enter.")
                input()
                continue
            roller.roll_dice(xy[: args.trials - len(roller.attempts)])
            a = roller.attempts[-1]
            print(f"trial {len(roller.attempts)}: {a.outcome}"
                  f"{' -> fallback ' + a.fallback if a.fallback else ''} ({a.seconds:.1f} s)", flush=True)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        if rec is not None:
            rec.close()
        try:
            rig.ctl.park()
        finally:
            rig.close()
    print(summary_text(args.policy, roller))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"dice-skill-{time.strftime('%Y%m%d-%H%M%S')}.json"
    f.write_text(json.dumps({"policy": args.policy, "summary": roller.summary(),
                             "attempts": [a.__dict__ for a in roller.attempts]}, indent=1, default=float))
    print(f"saved {f}")
    return 0


# ---------------------------------------------------------------------- demos
def rig_record_dice(args: argparse.Namespace) -> int:
    """Teleoperated demos. Something else drives the arm (the leader arm over ESP-NOW,
    or your hand with the torque off); I only watch: arm state 30 times a second and
    the dice corner of the camera. The action at each frame is where the arm was at
    the next one."""
    from ..learning import TASK, arm_state
    from ..learning.recorder import DiceView, LeRobotRecorder

    cfg = _cfg(args)
    rig = build_live_rig(cfg, args.arm, args.vacuum, Path(args.calib), need_arm_model=False)
    rig.table.start_stream()
    size = _size(args.size)
    view = DiceView(rig.perception.cam, rig.geom, size=size)
    rec = LeRobotRecorder(root=args.out, repo_id=args.repo_id, images={"overhead": size})
    print(CUP_IN_THE_WAY)
    if args.torque_off:
        input("The motors go off now. The arm first folds itself up, over several seconds, and then goes limp: keep clear "
              "until it stops, then hold it up. Press enter. ")
        rig.driver.torque(False)
    period = 1.0 / rig.ctl.limits.rate_hz
    try:
        while rec.episodes < args.episodes:
            input(f"\nDemo {rec.episodes + 1}/{args.episodes}: put a die in the tray, then press enter and go. "
                  f"Press enter again once it's down the tower.")
            done = threading.Event()
            threading.Thread(target=_set_on_enter, args=(done,), daemon=True).start()
            states, images = [], []
            nxt = time.monotonic()
            while not done.is_set():
                s, _ = arm_state(rig.ctl)
                states.append(s)
                images.append(view(rig.table.latest()))
                nxt += period
                time.sleep(max(0.0, nxt - time.monotonic()))
            if len(states) < 10:
                print("too short, not kept")
                continue
            keep = input(f"{len(states)} frames ({len(states) * period:.1f} s). Keep it? [Y/n] ").strip().lower() != "n"
            rec.start(TASK)
            for t in range(len(states) - 1):
                rec.add(states[t], states[t + 1], {"observation.images.overhead": images[t]})
            rec.end(keep=keep)
            print(f"{rec.episodes} kept, {rec.dropped} thrown away")
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        rec.close()
        if args.torque_off:
            input("Hold the arm up somewhere comfortable and press enter: the motors come back on. ")
            rig.driver.torque(True)
        rig.close()
    print(f"{rec.episodes} demos in {args.out}")
    return 0


def add_skill_parsers(rsub, common, in_words=lambda f: f) -> None:
    rd = rsub.add_parser("record-dice", help="record teleoperated dice demos as a LeRobot dataset")
    common(rd)
    rd.add_argument("--episodes", type=int, default=60)
    rd.add_argument("--out", default="datasets/dice-teleop")
    rd.add_argument("--repo-id", default="local/robotgammon-dice-teleop")
    rd.add_argument("--size", default="240x320", help="image height x width")
    rd.add_argument("--torque-off", action="store_true", help="motors off, so you can move the arm by hand")
    rd.set_defaults(func=in_words(rig_record_dice))

    ds = rsub.add_parser("dice-skill", help="trials of a dice policy, with the suction fallback")
    common(ds)
    ds.add_argument("--policy", default="scripted", help="'scripted' or a LeRobot pretrained_model folder")
    ds.add_argument("--trials", type=int, default=50)
    ds.add_argument("--device", default="cpu")
    ds.add_argument("--size", default="240x320")
    ds.add_argument("--record", default=None, help="also keep the successful tries as a LeRobot dataset here")
    ds.add_argument("--repo-id", default="local/robotgammon-dice-policy")
    ds.add_argument("--out", default="runs/dice-skill")
    ds.set_defaults(func=in_words(rig_dice_skill))


__all__ = ["add_skill_parsers", "make_gated_roller", "rig_dice_skill", "rig_record_dice"]
