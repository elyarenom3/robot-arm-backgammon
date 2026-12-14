"""Cube decisions from cubeless probabilities.

My own net only predicts cubeless outcome probabilities, so I turn them into cube
actions with Janowski's interpolation between a dead cube (no further doubling) and a
perfectly live one, weighted by a cube efficiency x (about 0.68 in contact positions,
higher in long races).

Money game, in units of the current cube, with W and L the average size of a win and
a loss given that it happens:
    take point TP = (L - 1/2) / (W + L + 1/2)
    cash point CP = (L + 1)   / (W + L + 1/2)
and the live cube equity is piecewise linear in p = P(win) between those points.

Match play does the same thing in match-winning-chance space: every outcome becomes the
MWC after it, read from the match equity table, and the take and cash points are where
the opponent is indifferent between taking and passing. I ignore recube vig in match
play, which is the usual simplification at 0-ply.
"""

from __future__ import annotations

from ..core.met import MatchEquityTable
from ..core.position import Position
from .base import CubeContext, CubeDecision, Probabilities

EPS = 1e-7


def cube_efficiency(pos: Position | None) -> float:
    """Janowski's x. gnubg uses 0.68 for contact and a pip-dependent value in races."""
    if pos is None or not pos.is_race():
        return 0.68
    pips = pos.pips()[0]
    return max(0.6, min(0.7, 0.55 + 0.00125 * pips))


def _w_l(p: Probabilities) -> tuple[float, float]:
    w = 1.0 + (p.win_gammon + p.win_backgammon) / p.win if p.win > EPS else 1.0
    lose = 1.0 - p.win
    l_ = 1.0 + (p.lose_gammon + p.lose_backgammon) / lose if lose > EPS else 1.0
    return w, l_


def money_live_equity(p: Probabilities, owner: str) -> float:
    """Janowski's fully live cube equity, per unit cube, for the player on roll."""
    w, l_ = _w_l(p)
    tp = (l_ - 0.5) / (w + l_ + 0.5)
    cp = (l_ + 1.0) / (w + l_ + 0.5)
    x = p.win
    if owner == "centre":
        if x <= tp:
            return -l_ + (-1.0 + l_) * x / tp if tp > EPS else -1.0
        if x < cp:
            return -1.0 + 2.0 * (x - tp) / (cp - tp)
        return 1.0 + (w - 1.0) * (x - cp) / (1.0 - cp) if cp < 1 - EPS else 1.0
    if owner == "me":
        if x <= cp:
            return -l_ + (l_ + 1.0) * x / cp
        return 1.0 + (w - 1.0) * (x - cp) / (1.0 - cp) if cp < 1 - EPS else 1.0
    # opponent owns the cube
    if x < tp:
        return -l_ + (l_ - 1.0) * x / tp if tp > EPS else -1.0
    return -1.0 + (w + 1.0) * (x - tp) / (1.0 - tp)


def money_cubeful_equity(p: Probabilities, owner: str, x: float = 0.68, jacoby: bool = True) -> float:
    dead = p.equity
    if jacoby and owner == "centre":
        # Gammons do not count with a centred cube under Jacoby.
        dead = 2.0 * p.win - 1.0
    return x * money_live_equity(p, owner) + (1.0 - x) * dead


def money_cube_decision(p: Probabilities, ctx: CubeContext, x: float = 0.68) -> CubeDecision:
    nd = money_cubeful_equity(p, ctx.owner, x, ctx.jacoby)
    dt = 2.0 * money_cubeful_equity(p, "opp", x, jacoby=False)
    dp = 1.0
    d = CubeDecision.from_equities(nd, dt, dp, p)
    if not ctx.can_double():
        d.should_double = False
        d.text = "Cannot double"
    return d


# ---------------------------------------------------------------------- match play
def _outcome_mwc(ctx: CubeContext, met: MatchEquityTable, cube: int) -> dict[str, float]:
    """MWC after each outcome of this game with the cube at `cube`."""
    a, b = ctx.my_away, ctx.opp_away
    cp = ctx.crawford_played or ctx.crawford

    def mwc(my_away: int, opp_away: int) -> float:
        return met.mwc(my_away, opp_away, crawford_played=cp)

    return {
        "win1": mwc(a - cube, b),
        "win2": mwc(a - 2 * cube, b),
        "win3": mwc(a - 3 * cube, b),
        "lose1": mwc(a, b - cube),
        "lose2": mwc(a, b - 2 * cube),
        "lose3": mwc(a, b - 3 * cube),
    }


def _dead_mwc(p: Probabilities, o: dict[str, float]) -> float:
    win_single = p.win - p.win_gammon
    win_gammon = p.win_gammon - p.win_backgammon
    lose_single = (1 - p.win) - p.lose_gammon
    lose_gammon = p.lose_gammon - p.lose_backgammon
    return (
        win_single * o["win1"]
        + win_gammon * o["win2"]
        + p.win_backgammon * o["win3"]
        + lose_single * o["lose1"]
        + lose_gammon * o["lose2"]
        + p.lose_backgammon * o["lose3"]
    )


def _avg(p: Probabilities, o: dict[str, float], side: str) -> float:
    if side == "win":
        if p.win <= EPS:
            return o["win1"]
        return (
            (p.win - p.win_gammon) * o["win1"]
            + (p.win_gammon - p.win_backgammon) * o["win2"]
            + p.win_backgammon * o["win3"]
        ) / p.win
    lose = 1 - p.win
    if lose <= EPS:
        return o["lose1"]
    return (
        (lose - p.lose_gammon) * o["lose1"]
        + (p.lose_gammon - p.lose_backgammon) * o["lose2"]
        + p.lose_backgammon * o["lose3"]
    ) / lose


def match_cube_decision(
    p: Probabilities, ctx: CubeContext, met: MatchEquityTable | None = None, x: float = 0.68
) -> CubeDecision:
    """Cube action in match play, returned as equities normalised to the current cube."""
    met = met or MatchEquityTable.default()
    c = ctx.cube
    now = _outcome_mwc(ctx, met, c)
    dbl = _outcome_mwc(ctx, met, 2 * c)
    win_avg_now, lose_avg_now = _avg(p, now, "win"), _avg(p, now, "lose")
    win_avg_dbl, lose_avg_dbl = _avg(p, dbl, "win"), _avg(p, dbl, "lose")
    cash_now = now["win1"]  # MWC if the opponent passes a double now

    # Opponent's take point at 2c (dead cube after the take): p where my MWC playing on
    # equals my MWC when they pass.
    denom = win_avg_dbl - lose_avg_dbl
    my_cash_point = (cash_now - lose_avg_dbl) / denom if abs(denom) > EPS else 1.0

    # Their cash point against me at the current cube: below this p they would double me out.
    opp_cash = now["lose1"]
    denom_now = win_avg_now - lose_avg_now
    their_cash_point = (opp_cash - lose_avg_now) / denom_now if abs(denom_now) > EPS else 0.0
    their_cash_point = max(0.0, min(1.0, their_cash_point))
    my_cash_point = max(0.0, min(1.0, my_cash_point))

    def live(p_win: float, lo_p: float, lo_v: float, hi_p: float, hi_v: float, end0: float, end1: float) -> float:
        if p_win <= lo_p:
            return end0 + (lo_v - end0) * (p_win / lo_p if lo_p > EPS else 1.0)
        if p_win >= hi_p:
            return hi_v + (end1 - hi_v) * ((p_win - hi_p) / (1 - hi_p) if hi_p < 1 - EPS else 1.0)
        return lo_v + (hi_v - lo_v) * (p_win - lo_p) / (hi_p - lo_p)

    w = p.win
    dead_nd = _dead_mwc(p, now)
    can_be_doubled_out = ctx.owner in ("centre", "opp") and not ctx.crawford
    can_cash = ctx.owner in ("centre", "me") and not ctx.crawford
    lo_p, lo_v = (their_cash_point, opp_cash) if can_be_doubled_out else (0.0, lose_avg_now)
    hi_p, hi_v = (my_cash_point, cash_now) if can_cash else (1.0, win_avg_now)
    live_nd = live(w, lo_p, lo_v, hi_p, hi_v, lose_avg_now, win_avg_now)
    nd_mwc = x * live_nd + (1 - x) * dead_nd

    dead_dt = _dead_mwc(p, dbl)
    # After a take the opponent owns 2c, so they can redouble me out below my take point
    # at 4c, unless 2c already wins them the match (then the redouble is pointless).
    if 2 * c < ctx.opp_away:
        quad = _outcome_mwc(ctx, met, 4 * c)
        win_avg_q, lose_avg_q = _avg(p, quad, "win"), _avg(p, quad, "lose")
        dq = win_avg_q - lose_avg_q
        my_tp_4c = (dbl["lose1"] - lose_avg_q) / dq if abs(dq) > EPS else 0.0
        my_tp_4c = max(0.0, min(1.0, my_tp_4c))
        live_dt = live(w, my_tp_4c, dbl["lose1"], 1.0, win_avg_dbl, lose_avg_dbl, win_avg_dbl)
    else:
        live_dt = dead_dt
    dt_mwc = x * live_dt + (1 - x) * dead_dt
    dp_mwc = cash_now

    # Normalise MWC to equity at the current cube (-1 = lose c, +1 = win c).
    lo, hi = now["lose1"], now["win1"]

    def eq(m: float) -> float:
        return 2.0 * (m - lo) / (hi - lo) - 1.0 if hi - lo > EPS else 0.0

    d = CubeDecision.from_equities(eq(nd_mwc), eq(dt_mwc), eq(dp_mwc), p)
    d.extra = {"nd_mwc": nd_mwc, "dt_mwc": dt_mwc, "dp_mwc": dp_mwc, "x": x}
    if not ctx.can_double():
        d.should_double = False
        d.text = "Crawford game, no double" if ctx.crawford else "Cannot double"
    # A cube that is already worth the match to me is dead: doubling gains nothing.
    if c >= ctx.my_away and ctx.owner == "me":
        d.should_double = False
        d.text = "Dead cube"
    return d


def cube_decision_from_probs(p: Probabilities, ctx: CubeContext, pos: Position | None = None) -> CubeDecision:
    x = cube_efficiency(pos)
    if ctx.is_money:
        return money_cube_decision(p, ctx, x)
    return match_cube_decision(p, ctx, None, x)
