"""Cartesian motion: straight segments with trapezoidal timing, streamed as small steps.

Two habits from people who measured this arm carefully, which I bake in:
  * always finish a move travelling in the same direction ("end downhill"): the joints'
    resting point depends on which way they last moved (friction bands of 1-3 degrees
    on stock gains), so a consistent final approach turns that into a constant offset
    that calibration can learn, instead of random scatter;
  * plan the path myself and stream T:1041 steps rather than letting the firmware smooth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class MotionLimits:
    v_max: float = 150.0  # mm/s
    a_max: float = 400.0  # mm/s^2
    v_descend: float = 20.0  # mm/s for the last centimetres down onto a checker
    rate_hz: float = 30.0


def trapezoid_profile(distance: float, v_max: float, a_max: float, rate_hz: float) -> np.ndarray:
    """Fractions s(t) in [0, 1] of a trapezoidal (or triangular) move, sampled at rate_hz."""
    if distance <= 1e-9:
        return np.array([1.0])
    t_acc = v_max / a_max
    d_acc = 0.5 * a_max * t_acc**2
    if 2 * d_acc >= distance:  # triangular: never reaches v_max
        t_acc = math.sqrt(distance / a_max)
        v_peak = a_max * t_acc
        t_flat = 0.0
    else:
        v_peak = v_max
        t_flat = (distance - 2 * d_acc) / v_max
    total = 2 * t_acc + t_flat
    n = max(1, int(math.ceil(total * rate_hz)))
    ts = np.linspace(0, total, n + 1)[1:]
    s = np.empty_like(ts)
    for i, t in enumerate(ts):
        if t < t_acc:
            d = 0.5 * a_max * t * t
        elif t < t_acc + t_flat:
            d = 0.5 * a_max * t_acc**2 + v_peak * (t - t_acc)
        else:
            tr = total - t
            d = distance - 0.5 * a_max * tr * tr
        s[i] = min(1.0, d / distance)
    s[-1] = 1.0
    return s


def segment(start: np.ndarray, goal: np.ndarray, limits: MotionLimits, v_max: float | None = None) -> np.ndarray:
    """Waypoints (N, k) from start to goal; any extra columns (pitch) interpolate too."""
    start = np.asarray(start, float)
    goal = np.asarray(goal, float)
    dist = float(np.linalg.norm(goal[:3] - start[:3]))
    s = trapezoid_profile(dist, v_max or limits.v_max, limits.a_max, limits.rate_hz)
    return start[None, :] + s[:, None] * (goal - start)[None, :]


def approach_points(target: np.ndarray, z_safe: float, approach_dir: np.ndarray, approach_offset: float = 3.0,
                    z_approach: float = 15.0) -> list[np.ndarray]:
    """Above the target, then a short final leg that always comes from the same side.

    target is (x, y, z) in the board frame; approach_dir is a unit xy vector giving the
    direction of travel on the final leg (I use "away from the robot")."""
    d = np.asarray(approach_dir, float)
    d = d / (np.linalg.norm(d) or 1.0)
    above = np.array([target[0] - d[0] * approach_offset, target[1] - d[1] * approach_offset, z_safe])
    pre = np.array([target[0] - d[0] * approach_offset, target[1] - d[1] * approach_offset, target[2] + z_approach])
    final_above = np.array([target[0], target[1], target[2] + z_approach])
    return [above, pre, final_above]


def path_xy_polyline(points: list[np.ndarray]) -> np.ndarray:
    return np.array([[p[0], p[1]] for p in points])
