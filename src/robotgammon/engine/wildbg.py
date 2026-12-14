"""wildbg over its HTTP JSON API.

    docker build -t wildbg -f docker/wildbg.Dockerfile docker
    docker run -d --name wildbg -p 8082:8082 wildbg

I use wildbg as a fast second opinion next to gnubg: the side screen shows when the two
engines disagree, which makes for good commentary.

API facts I checked in wildbg's web crate:
  GET /move?die1=3&die2=1&p1=..&p24=..&p25=..&p0=..[&x_away=&o_away=]
  GET /eval?p...
  * p1..p24 are points from the point of view of the player on roll (x), who moves
    24 -> 1; x's checkers are positive, the opponent's (o) negative;
  * p25 is x's bar (positive) and p0 is o's bar (negative);
  * only money games and 1-pointers are supported (x_away = o_away = 1);
  * /move returns {"moves": [{"play": [{"from": 24, "to": 18}, ...],
    "probabilities": {"win", "winG", "winBg", "loseG", "loseBg"}}]} best first;
  * /eval returns {"cube": {"double", "accept", "equityCubeless", "equityNoDouble",
    "equityDoubleTake"}, "probabilities": {...}}.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

from ..core.moves import legal_plays
from ..core.notation import apply_segments
from ..core.position import Position
from .base import CubeContext, CubeDecision, Engine, MoveEval, Probabilities


def position_params(pos: Position) -> dict[str, int]:
    params: dict[str, int] = {}
    for i, c in enumerate(pos.to_signed()):
        if c:
            params[f"p{i + 1}"] = c
    if pos.me[24]:
        params["p25"] = pos.me[24]
    if pos.opp[24]:
        params["p0"] = -pos.opp[24]
    return params


def _probs(d: dict) -> Probabilities:
    return Probabilities(d["win"], d["winG"], d["winBg"], d["loseG"], d["loseBg"])


class WildbgEngine(Engine):
    def __init__(self, url: str = "http://localhost:8082", timeout: float = 5.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.name = "wildbg"

    def _get(self, path: str, params: dict) -> dict:
        q = urllib.parse.urlencode(params)
        with urllib.request.urlopen(f"{self.url}{path}?{q}", timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    @staticmethod
    def _away(ctx: CubeContext | None) -> dict[str, int]:
        if ctx is None or ctx.is_money:
            return {}
        if ctx.my_away == 1 and ctx.opp_away == 1:
            return {"x_away": 1, "o_away": 1}
        # wildbg has no general match play yet; I fall back to money equities.
        return {}

    def rank_plays(self, pos: Position, dice: tuple[int, int], ctx: CubeContext | None = None) -> list[MoveEval]:
        plays = legal_plays(pos, *dice)
        params = {"die1": dice[0], "die2": dice[1], **position_params(pos), **self._away(ctx)}
        data = self._get("/move", params)
        out: list[MoveEval] = []
        for m in data["moves"]:
            segs = [(s["from"], s["to"], False) for s in m["play"]]
            target = apply_segments(pos, segs)
            match = next((p for p in plays if p.result == target), None)
            if match is None:
                raise RuntimeError(f"wildbg play {m['play']} is not legal by my rules")
            probs = _probs(m["probabilities"])
            out.append(MoveEval(match, probs.equity, probs))
        return out

    def evaluate(self, pos: Position, ctx: CubeContext | None = None) -> Probabilities:
        data = self._get("/eval", {**position_params(pos), **self._away(ctx)})
        return _probs(data["probabilities"])

    def cube_decision(self, pos: Position, ctx: CubeContext) -> CubeDecision:
        if not ctx.is_money:
            return super().cube_decision(pos, ctx)
        data = self._get("/eval", position_params(pos))
        cube = data["cube"]
        d = CubeDecision.from_equities(
            float(cube["equityNoDouble"]), float(cube["equityDoubleTake"]), 1.0, _probs(data["probabilities"])
        )
        d.should_double = bool(cube["double"]) and ctx.can_double()
        d.should_take = bool(cube["accept"])
        return d
