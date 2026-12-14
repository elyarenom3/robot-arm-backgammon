"""The numbers from a session at the table: how well the arm moved, how well the camera
read, how often somebody had to step in, whether the dice look fair, and how well the
human played.

A session (real rig, simulator or the ROS graph) leaves these files behind:

    <stem>-turns.jsonl    one line per turn (manager/fsm.py TurnStats)
    <stem>-session.json   dice throws, interventions, how long it all took
    <stem>.mat            the match record, for scoring the human's play

`robotgammon report <folder or stem>` reads them and prints a Markdown report. Every
section works with whatever is there: an old run with only the turns file still gets
its timing numbers.

The perception numbers that need ground truth (per-point accuracy, exact board match
before and after the rule filter, dice read accuracy) can't come from a real game,
because nobody tells me the truth there. scripts/bench_perception.py measures those on
rendered tables.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .error_rate import ErrorReport
from .stats import chi_square_dice


@dataclass
class RunRecord:
    stem: str
    turns: list[dict]
    session: dict = field(default_factory=dict)
    games: list = field(default_factory=list)  # core.game.Game, replayed from the .mat
    human: str = "black"


def find_stem(path: str | Path) -> Path:
    """A folder means its newest run; anything else is taken as a stem (with or
    without one of the run's suffixes)."""
    p = Path(path)
    if p.is_dir():
        runs = sorted(p.glob("*-turns.jsonl"), key=lambda f: f.stat().st_mtime)
        if not runs:
            raise FileNotFoundError(f"no *-turns.jsonl in {p}")
        return runs[-1].with_name(runs[-1].name[: -len("-turns.jsonl")])
    for suffix in ("-turns.jsonl", "-session.json", ".mat", ".sgf"):
        if p.name.endswith(suffix):
            return p.with_name(p.name[: -len(suffix)])
    return p


def load_run(path: str | Path) -> RunRecord:
    stem = find_stem(path)
    turns_file = stem.with_name(stem.name + "-turns.jsonl")
    turns = [json.loads(line) for line in turns_file.read_text().splitlines() if line.strip()]
    session_file = stem.with_name(stem.name + "-session.json")
    session = json.loads(session_file.read_text()) if session_file.exists() else {}
    robot = session.get("robot", "white")
    rec = RunRecord(stem.name, turns, session, human="black" if robot == "white" else "white")
    mat = stem.with_name(stem.name + ".mat")
    if mat.exists():
        from ..records.readers import read_mat, replay

        rec.games = [replay(g) for g in read_mat(mat.read_text())]
    return rec


# ---------------------------------------------------------------------- numbers
def _spread(values) -> dict:
    x = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def manipulation(turns: list[dict]) -> dict:
    robot = [t for t in turns if t.get("color") == "robot"]
    picks = [p for t in robot for p in t.get("picks", [])]
    errors = [e for t in robot for e in t.get("place_errors", [])]
    transfers = sum(t.get("transfers", 0) for t in robot)
    moved = [t for t in robot if t.get("transfers")]
    return {
        "turns": len(robot),
        "transfers": transfers,
        "picks": len(picks),
        "picked_first_try": sum(1 for p in picks if p == 1),
        "picked": sum(1 for p in picks if p >= 1),
        "place_error_mm": _spread(errors),
        "place_not_found": sum(1 for e in errors if e is None),
        "corrections": sum(t.get("corrections", 0) for t in robot),
        "transfer_seconds": _spread([s for t in robot for s in t.get("transfer_seconds", [])]),
        # Whole turns: roll, think, move every checker, check the board.
        "turn_seconds": _spread([t.get("seconds") for t in moved]),
        "seconds_per_checker": _spread([t["seconds"] / t["transfers"] for t in moved if t.get("seconds")]),
        # Mean seconds per turn in each phase, over the turns that had one.
        "phases": {k: round(float(np.mean(v)), 2) for k, v in _phases(robot).items()},
    }


def _phases(robot: list[dict]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for t in robot:
        for k, v in (t.get("phases") or {}).items():
            out.setdefault(k, []).append(float(v))
    order = ["cube", "roll", "read", "think", "look", "move", "check"]
    return {k: out[k] for k in sorted(out, key=lambda k: order.index(k) if k in order else len(order))}


def perception(turns: list[dict], session: dict) -> dict:
    human = [t for t in turns if t.get("color") == "human" and t.get("play")]
    throws = session.get("throws", [])
    kinds = Counter(i.get("kind") for i in session.get("interventions", []))
    return {
        "human_moves": len(human),
        "confidence": _spread([t.get("confidence") for t in human]),
        "frames": _spread([t.get("frames") for t in human if t.get("frames")]),
        "asked_which_move": kinds.get("which_move", 0),
        "throws": len(throws),
        "cocked": sum(1 for t in throws if t.get("cocked")),
        "dice_asked": sum(1 for t in throws if t.get("asked")),
    }


def system(turns: list[dict], session: dict, games_in_record: int = 0) -> dict:
    inter = session.get("interventions", [])
    started = session.get("games_started") or max([t.get("game", 0) for t in turns] or [0]) or games_in_record
    finished = session.get("games_finished", games_in_record)
    seconds = session.get("seconds") or sum(t.get("seconds", 0.0) for t in turns)
    touched = {i.get("game") for i in inter}
    clean = sum(1 for g in range(1, finished + 1) if g not in touched) if finished else 0
    return {
        "games_started": started,
        "games_finished": finished,
        "games_clean": clean,
        "seconds": seconds,
        "interventions": len(inter),
        "by_kind": dict(Counter(i.get("kind") for i in inter)),
        "mtbi_seconds": seconds / len(inter) if inter else None,
    }


def dice_faces(turns: list[dict], session: dict) -> list[int]:
    """Every die I read. The session's throws include the opening rolls; old runs
    without a session file fall back on the dice of each turn."""
    throws = session.get("throws")
    if throws:
        return [int(v) for t in throws if t.get("dice") for v in t["dice"]]
    return [int(v) for t in turns if t.get("dice") for v in t["dice"]]


def dice_fairness(faces: list[int]) -> dict:
    counts = Counter(faces)
    chi2, p = chi_square_dice(faces)
    return {"n": len(faces), "counts": {f: counts.get(f, 0) for f in range(1, 7)}, "chi2": chi2, "p": p}


def human_play(games: list, reference, human: str = "black") -> list[ErrorReport]:
    from ..core.position import Color
    from .error_rate import score_game

    color = Color.BLACK if human == "black" else Color.WHITE
    return [score_game(g, reference, color=color) for g in games]


# ---------------------------------------------------------------------- text
def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100.0 * a / b:.1f}%)" if b else "-"


def _sp(d: dict, unit: str = "", digits: int = 1) -> str:
    if not d.get("n"):
        return "-"
    f = f"{{:.{digits}f}}"
    return (f"mean {f.format(d['mean'])}{unit}, p95 {f.format(d['p95'])}{unit}, "
            f"max {f.format(d['max'])}{unit} (n={d['n']})")


def _minutes(s: float | None) -> str:
    if s is None:
        return "-"
    return f"{s / 60:.1f} min" if s >= 90 else f"{s:.0f} s"


def blunder_line(d) -> str:
    return f"{d.dice[0]}-{d.dice[1]}: played {d.chosen}, {d.best} was better by {d.loss:.3f}"


def format_report(rec: RunRecord, reference=None, reference_name: str = "") -> str:
    m = manipulation(rec.turns)
    pc = perception(rec.turns, rec.session)
    sy = system(rec.turns, rec.session, len(rec.games))
    faces = dice_faces(rec.turns, rec.session)
    df = dice_fairness(faces)
    out = [f"# Session report: {rec.stem}", ""]
    out.append(f"{sy['games_finished']} of {sy['games_started']} game(s) finished in {_minutes(sy['seconds'])}, "
               f"{m['turns']} robot turns, {pc['human_moves']} human moves read.")
    out += ["", "## Arm", "", "| | |", "|---|---|"]
    out.append(f"| checkers moved | {m['transfers']} |")
    if m["picks"]:
        out.append(f"| picked up first try | {_pct(m['picked_first_try'], m['picks'])} |")
        out.append(f"| picked up at all | {_pct(m['picked'], m['picks'])} |")
    if m["place_error_mm"].get("n") or m["place_not_found"]:
        out.append(f"| placement error, camera, arm parked | {_sp(m['place_error_mm'], ' mm')} |")
        if m["place_not_found"]:
            out.append(f"| placed checkers I couldn't find | {m['place_not_found']} |")
    out.append(f"| re-placed after checking (regrasp rate) | {_pct(m['corrections'], m['transfers'])} |")
    if m["transfer_seconds"].get("n"):
        out.append(f"| pick and place, per checker | {_sp(m['transfer_seconds'], ' s')} |")
    out.append(f"| whole turn, per checker | {_sp(m['seconds_per_checker'], ' s')} |")
    out.append(f"| whole robot turn | {_sp(m['turn_seconds'], ' s')} |")
    if m.get("phases"):
        out.append("| where a turn goes (mean) | " + ", ".join(f"{k} {v:.1f} s" for k, v in m["phases"].items()) + " |")
    out += ["", "## Eyes", "", "| | |", "|---|---|"]
    out.append(f"| human moves read | {pc['human_moves']} |")
    out.append(f"| confidence when I accepted a move | {_sp(pc['confidence'], '', 3)} |")
    out.append(f"| frames to read a move | {_sp(pc['frames'], '', 0)} |")
    out.append(f"| had to ask which move | {pc['asked_which_move']} |")
    if pc["throws"]:
        out.append(f"| dice throws | {pc['throws']} |")
        out.append(f"| cocked | {_pct(pc['cocked'], pc['throws'])} |")
        out.append(f"| couldn't read, asked | {pc['dice_asked']} |")
    out += ["", "## Help needed", "", "| | |", "|---|---|"]
    out.append(f"| interventions | {sy['interventions']}"
               + (f" ({', '.join(f'{v} {k}' for k, v in sorted(sy['by_kind'].items()))})" if sy["by_kind"] else "")
               + " |")
    if sy["games_finished"]:
        out.append(f"| games with no intervention | {sy['games_clean']}/{sy['games_finished']} |")
    out.append("| mean time between interventions | "
               + (_minutes(sy["mtbi_seconds"]) if sy["mtbi_seconds"] else f"none in {_minutes(sy['seconds'])}") + " |")
    out += ["", "## Dice", ""]
    if df["n"]:
        out.append("| face | " + " | ".join(str(f) for f in range(1, 7)) + " |")
        out.append("|---" * 7 + "|")
        out.append("| count | " + " | ".join(str(df["counts"][f]) for f in range(1, 7)) + " |")
        out.append("")
        out.append(f"Chi-square {df['chi2']:.2f} on 5 degrees of freedom, p = {df['p']:.3f} over {df['n']} dice.")
        if df["n"] < 600:
            out.append("That's too few to say much; I want 1000 or more before calling the tower fair or not.")
        elif df["p"] < 0.01:
            out.append("That's suspicious: look at the tower baffles and the tray floor.")
    else:
        out.append("No dice recorded.")
    if rec.games and reference is not None:
        out += ["", f"## Your play (scored by {reference_name or 'the reference engine'})", ""]
        reports = human_play(rec.games, reference, rec.human)
        for i, r in enumerate(reports, 1):
            out.append(f"Game {i}: PR {r.approx_pr:.1f} over {r.unforced} unforced decisions "
                       f"({r.error_rate_memg:.1f} mEMG).")
            for d in [d for d in r.blunders(3) if d.loss > 0.0]:
                out.append(f"- {blunder_line(d)}")
            out.append("")
        if len(reports) > 1:
            total = ErrorReport([d for r in reports for d in r.decisions])
            out.append(f"Whole session: PR {total.approx_pr:.1f} over {total.unforced} decisions.")
    return "\n".join(out).rstrip() + "\n"


__all__ = ["RunRecord", "blunder_line", "dice_fairness", "dice_faces", "find_stem", "format_report", "human_play",
           "load_run", "manipulation", "perception", "system"]
