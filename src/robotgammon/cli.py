"""Command line entry point: `robotgammon <command>`.

    robotgammon play [--engine gnubg] [--length 5]   play the engine in the terminal
    robotgammon duel A B [--games N]                 engine vs engine with paired dice
    robotgammon sim [--games N]                      full robot game in simulation
    robotgammon report RUN [--engine gnubg]          the numbers from a session (folder or stem)
    robotgammon rig ...                              calibrate and play the real robot (see README.md)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _cmd_play(args: argparse.Namespace) -> int:
    from .core.position import Color
    from .engine import make_engine
    from .play import RandomDice, play_match
    from .play.terminal import LoudEnginePlayer, TerminalPlayer
    from .records import MatchLog

    engine = make_engine(args.engine)
    robot = LoudEnginePlayer(engine, name="robot")
    robot.color = Color.WHITE
    human = TerminalPlayer(name=args.name, hint_engine=engine if args.hints else None)
    log = MatchLog(length=args.length, white_name="robot", black_name=args.name)
    try:
        play_match(args.length, robot, human, RandomDice(args.seed), log, max_games=args.games)
    except (KeyboardInterrupt, EOFError):
        print("\nStopping. Saving what we played.")
    sgf, mat = log.save(Path(args.out))
    print(f"Saved {sgf} and {mat}")
    return 0


def _cmd_duel(args: argparse.Namespace) -> int:
    from .engine import make_engine
    from .eval.duel import duel

    a, b = make_engine(args.a), make_engine(args.b)
    res = duel(a, b, games=args.games, length=args.length, seed=args.seed, use_cube=not args.cubeless)
    print(res.summary())
    return 0


def _cmd_sim(args: argparse.Namespace) -> int:
    from .sim.session import run_sim_session

    return run_sim_session(args)


def _cmd_report(args: argparse.Namespace) -> int:
    from .eval.session_report import format_report, load_run

    rec = load_run(args.run)
    reference = None
    if args.engine != "none" and rec.games:
        from .engine import make_engine

        try:
            reference = make_engine(args.engine)
        except Exception as e:
            print(f"{args.engine} unavailable ({e}); scoring with the heuristic engine")
            reference = make_engine("heuristic")
            args.engine = "heuristic"
    text = format_report(rec, reference, args.engine)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robotgammon", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("play", help="play against an engine in the terminal")
    p.add_argument("--engine", default="gnubg")
    p.add_argument("--length", type=int, default=5, help="match length, 0 for money")
    p.add_argument("--games", type=int, default=1, help="money games to play when --length 0")
    p.add_argument("--name", default="human")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--hints", action="store_true")
    p.add_argument("--out", default="runs/terminal")
    p.set_defaults(func=_cmd_play)

    d = sub.add_parser("duel", help="engine vs engine with paired dice")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--games", type=int, default=200)
    d.add_argument("--length", type=int, default=0)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--cubeless", action="store_true")
    d.set_defaults(func=_cmd_duel)

    s = sub.add_parser("sim", help="play full games with the simulated rig")
    s.add_argument("--games", type=int, default=1)
    s.add_argument("--length", type=int, default=3)
    s.add_argument("--robot-engine", default="gnubg")
    s.add_argument("--human-engine", default="heuristic")
    s.add_argument("--perception", choices=["render", "oracle"], default="render")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="runs/sim")
    s.add_argument("--ui", action="store_true", help="serve the side screen while simulating")
    s.add_argument("--no-cnn", action="store_true", help="read dice with the template reader only")
    s.set_defaults(func=_cmd_sim)

    r = sub.add_parser("report", help="arm, camera, dice and play numbers from a session")
    r.add_argument("run", help="a run folder (its newest session) or a session stem")
    r.add_argument("--engine", default="gnubg:2", help="engine that scores the human's play, or 'none'")
    r.add_argument("--out", default=None, help="write the Markdown here instead of printing it")
    r.set_defaults(func=_cmd_report)

    from .rig.commands import add_rig_parser

    add_rig_parser(sub)

    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
