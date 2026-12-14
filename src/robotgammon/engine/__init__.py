"""Move and cube engines behind one interface.

`make_engine` reads the short specs I use in configs and on the command line:
    gnubg            gnubg at 3-ply (checker play and cube)
    gnubg:2          gnubg at 2-ply
    wildbg           wildbg at http://localhost:8082
    wildbg:http://host:port
    net:path/to/model.pt[:plies]
    heuristic, random
"""

from __future__ import annotations

from .base import CubeContext, CubeDecision, Engine, MoveEval, Probabilities


def make_engine(spec: str) -> Engine:
    name, _, arg = spec.partition(":")
    name = name.strip().lower()
    if name == "gnubg":
        from .gnubg_engine import GnubgEngine, GnubgSettings

        plies = int(arg) if arg else 3
        return GnubgEngine(GnubgSettings(checker_plies=plies, cube_plies=plies))
    if name == "wildbg":
        from .wildbg import WildbgEngine

        return WildbgEngine(arg or "http://localhost:8082")
    if name == "net":
        from ..td.agent import NetEngine

        path, _, plies = arg.partition(":")
        return NetEngine.load(path, plies=int(plies) if plies else 0)
    if name == "heuristic":
        from .simple import HeuristicEngine

        return HeuristicEngine()
    if name == "random":
        from .simple import RandomEngine

        return RandomEngine()
    raise ValueError(f"unknown engine {spec!r}")


__all__ = ["CubeContext", "CubeDecision", "Engine", "MoveEval", "Probabilities", "make_engine"]
