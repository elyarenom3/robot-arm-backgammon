"""Small statistics helpers for benchmark tables."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and a percentile bootstrap confidence interval."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def chi_square_dice(rolls: Sequence[int]) -> tuple[float, float]:
    """Chi-square statistic and p-value that single-die faces are uniform.

    I run this over every die the tower produces (>= 1000 rolls) as a fairness check.
    """
    counts = np.bincount(np.asarray(rolls, dtype=int), minlength=7)[1:7]
    n = counts.sum()
    if n == 0:
        return 0.0, 1.0
    expected = n / 6.0
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    try:
        from scipy.stats import chi2 as chi2_dist

        p = float(chi2_dist.sf(chi2, df=5))
    except ImportError:  # pragma: no cover - scipy is optional
        # Wilson-Hilferty approximation for 5 degrees of freedom.
        k = 5.0
        z = ((chi2 / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))
        from math import erf, sqrt

        p = 0.5 * (1 - erf(z / sqrt(2)))
    return chi2, p


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Success rate and its Wilson score interval (95% by default). Better behaved than
    the plain +-1.96 sigma at 50 trials and rates near 0 or 1."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)
