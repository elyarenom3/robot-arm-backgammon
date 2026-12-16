"""Working out where the arm goes wrong from a checker it carried around.

The camera can't see the cup (the arm is in the way), only where a checker ends up. And a
checker doesn't hang from the middle of the cup: if the arm was 3 mm off when it picked it
up, it's carried 3 mm off centre, and that offset swings round with the base on the way.
So what I measure for a pick at p and a place at c is not e(c), but

    landed - c  =  e(c)  -  R(turn of the base from p to c) e(p)

I ignored that at first, fitted `landed - c` as if it were e(c), and the calibrated arm was
hardly better than the raw one: 2 to 3 mm off on average in the simulator, against about
0.6 mm done this way.

To get e back out I use what I know about arms like this. Everything wrong with the arm
itself (encoder offsets, sag, slop) depends on how far it's reaching and not on which way
it's facing, so it's a function of the reach r, pointing outwards and sideways. Where the
base sits on the table is wrong by the same shift everywhere. Add a little of anything
else, varying slowly over the table:

    e(x) = shift + Q(bearing of x) [outwards(r), sideways(r)] + a bit of f(x)

Every part is a Gaussian process (or a line with a prior), so the answer is one linear
solve, with the sizes and length scales picked by marginal likelihood.

One thing can't be seen this way: an offset of the cup that's the same at every reach. It
cancels exactly between picking up and putting down, which is also why it does no harm to
where checkers land. It only puts the cup off centre on what it picks up, and
scripts/measure_tool.py is there to keep that small.
"""

from __future__ import annotations

import itertools

import numpy as np

SHIFT = 4.0  # mm: how well I know where the base is (a tape measure)
TURN = 0.012  # rad: and which way it's facing, with the base encoder's offset
STRETCH = 0.012  # mm per mm of reach


def _turns(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


class CarriedFit:
    """The cup's error field, from places c, picks p and where the checker landed.

    Now and then the camera is 3 mm out about a checker (its rim lost against a point of
    much the same colour), which spoils that measurement and the next one, so the ones
    that don't fit with the rest get left out."""

    def __init__(self, commanded, picked, landed, base_xy):
        self.base = np.asarray(base_xy, float)
        c, p, at = (np.asarray(v, float)[:, :2] for v in (commanded, picked, landed))
        use = np.ones(len(c), bool)
        for _ in range(3):
            self._fit(c[use], p[use], at[use])
            # How far each one is from what the model says, with itself left out.
            off = np.linalg.norm(self._left_out, axis=1)
            bad = off > max(1.5, 4.0 * np.median(off))
            if not bad.any() or use.sum() - bad.sum() < max(6, 0.8 * len(c)):
                break
            use[np.flatnonzero(use)[bad]] = False
        self.ignored = int((~use).sum())

    def _fit(self, c: np.ndarray, p: np.ndarray, at: np.ndarray) -> None:
        self.c, self.p = c, p
        n = len(c)
        y = (at - c).reshape(-1)
        self.turn = _turns(self._polar(self.c)[1] - self._polar(self.p)[1])
        h = (self._lines(self.c) - np.einsum("nij,njk->nik", self.turn, self._lines(self.p))).reshape(2 * n, -1)
        s = np.diag([SHIFT**2, SHIFT**2, STRETCH**2, TURN**2])
        lines = h @ s @ h.T
        by_reach = {ell: self._seen(lambda a, b, ell=ell: self._k_reach(a, b, ell)) for ell in (60.0, 120.0)}
        by_place = {ell: self._seen(lambda a, b, ell=ell: self._k_place(a, b, ell)) for ell in (60.0, 120.0, 240.0)}
        best = -np.inf
        for l1, s1, l2, s2, noise in itertools.product(by_reach, (0.1, 0.4, 1.0, 2.0), by_place, (0.05, 0.2, 0.5, 1.0),
                                                       (0.15, 0.3, 0.5, 0.8)):
            k = lines + s1**2 * by_reach[l1] + s2**2 * by_place[l2] + noise**2 * np.eye(2 * n)
            chol = np.linalg.cholesky(k)
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
            lml = -0.5 * y @ alpha - np.log(np.diag(chol)).sum()
            if lml > best:
                best, self.hyper, self.alpha, kept = lml, (l1, s1, l2, s2, noise), alpha, k
        self.w = s @ h.T @ self.alpha
        self._left_out = (self.alpha / np.diag(np.linalg.inv(kept))).reshape(n, 2)

    @property
    def shift(self) -> np.ndarray:
        """How far the base really is from where the config says."""
        return self.w[:2]

    def _polar(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = q - self.base
        return np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])

    def _lines(self, q: np.ndarray) -> np.ndarray:
        """Shift in x and y, stretch of the reach, turn of the base."""
        r, a = self._polar(q)
        t = _turns(a)
        f = np.zeros((len(q), 2, 4))
        f[:, 0, 0] = f[:, 1, 1] = 1.0
        f[:, :, 2] = t[:, :, 0] * (r - 200.0)[:, None]
        f[:, :, 3] = t[:, :, 1] * r[:, None]
        return f

    def _k_reach(self, a: np.ndarray, b: np.ndarray, ell: float) -> np.ndarray:
        (ra, ta), (rb, tb) = self._polar(a), self._polar(b)
        k = np.exp(-0.5 * (ra[:, None] - rb[None]) ** 2 / ell**2)
        return np.einsum("ij,iac,jbc->iajb", k, _turns(ta), _turns(tb))

    @staticmethod
    def _k_place(a: np.ndarray, b: np.ndarray, ell: float) -> np.ndarray:
        d2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return np.einsum("ij,ab->iajb", np.exp(-0.5 * d2 / ell**2), np.eye(2))

    def _seen(self, k) -> np.ndarray:
        """Covariance of the measurements, for an error field with covariance k."""
        c, p, t = self.c, self.p, self.turn
        out = (k(c, c) - np.einsum("iajc,jbc->iajb", k(c, p), t) - np.einsum("iac,icjb->iajb", t, k(p, c))
               + np.einsum("iac,icjd,jbd->iajb", t, k(p, p), t))
        return out.reshape(2 * len(c), 2 * len(c))

    def error(self, q) -> np.ndarray:
        """Where the cup lands minus where I sent it, at board points q, (N, 2)."""
        q = np.atleast_2d(np.asarray(q, float))[:, :2]
        l1, s1, l2, s2, _ = self.hyper
        a = self.alpha.reshape(-1, 2)
        back = np.einsum("nji,nj->ni", self.turn, a)

        def k(u, v):
            return s1**2 * self._k_reach(u, v, l1) + s2**2 * self._k_place(u, v, l2)

        return (self._lines(q) @ self.w + np.einsum("iajb,jb->ia", k(q, self.c), a)
                - np.einsum("iajb,jb->ia", k(q, self.p), back))
