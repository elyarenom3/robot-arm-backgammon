"""Fitting where the arm actually goes.

I command points in the nominal board frame and the camera (or a probe) tells me where
the cup really ended up. The landing error e(c) = observed(c) - c has a big smooth part
(mount position and yaw a bit off, encoder zero offsets, tool length: roughly affine)
and a small wobbly part (sag that varies with reach, friction offsets that depend on
the joint configuration). So I fit:

    e(c) = (A - I) c + b + r(c)

with A, b by least squares and r(.) a Gaussian process over (x, y) on the leftovers.
The GP also says where it is unsure, which is where the next calibration point should go.

To land on p I need a command c with c + e(c) = p; e is small and smooth, so a few
fixed-point steps c <- p - e(c) converge.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------- rigid / affine
def kabsch(src: np.ndarray, dst: np.ndarray, scale: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """R, t, s minimising |s R src + t - dst|^2 (Umeyama). Works in 2D or 3D."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(src.shape[1])
    sign[-1, -1] = np.sign(np.linalg.det(u @ vt)) or 1.0
    r = u @ sign @ vt
    s = float(np.trace(np.diag(d) @ sign) / a.var(0).sum()) if scale else 1.0
    t = mu_d - s * r @ mu_s
    return r, t, s


def fit_affine(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A, b minimising |A src + b - dst|^2."""
    src = np.asarray(src, float)
    x = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(x, np.asarray(dst, float), rcond=None)
    return sol[:-1].T, sol[-1]


# ---------------------------------------------------------------------- Gaussian process
@dataclass
class GP:
    """Zero-mean GP with an RBF kernel, one output, inputs scaled to millimetres."""

    length: float = 80.0
    signal: float = 1.0
    noise: float = 0.2
    x: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    alpha: np.ndarray = field(default_factory=lambda: np.zeros(0))
    chol: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def _k(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        return self.signal**2 * np.exp(-0.5 * d2 / self.length**2)

    def fit(self, x: np.ndarray, y: np.ndarray) -> GP:
        self.x = np.asarray(x, float)
        k = self._k(self.x, self.x) + (self.noise**2 + 1e-9) * np.eye(len(self.x))
        self.chol = np.linalg.cholesky(k)
        self.alpha = np.linalg.solve(self.chol.T, np.linalg.solve(self.chol, np.asarray(y, float)))
        return self

    def log_marginal(self, y: np.ndarray) -> float:
        return float(-0.5 * y @ self.alpha - np.log(np.diag(self.chol)).sum() - 0.5 * len(y) * np.log(2 * np.pi))

    def predict(self, x: np.ndarray, return_std: bool = False):
        x = np.atleast_2d(np.asarray(x, float))
        if len(self.x) == 0:
            mu = np.zeros(len(x))
            return (mu, np.full(len(x), self.signal)) if return_std else mu
        ks = self._k(x, self.x)
        mu = ks @ self.alpha
        if not return_std:
            return mu
        v = np.linalg.solve(self.chol, ks.T)
        var = np.maximum(self.signal**2 - (v * v).sum(0), 0.0)
        return mu, np.sqrt(var)

    @staticmethod
    def select(x: np.ndarray, y: np.ndarray, lengths=(30.0, 50.0, 80.0, 130.0, 200.0, 320.0),
               signals=(0.25, 0.5, 1.0, 2.0, 4.0), noises=(0.05, 0.1, 0.2, 0.4)) -> GP:
        """Grid search on the log marginal likelihood (type-II maximum likelihood)."""
        best, best_lml = None, -np.inf
        for ell, s, n in itertools.product(lengths, signals, noises):
            gp = GP(ell, s, n).fit(x, y)
            lml = gp.log_marginal(np.asarray(y, float))
            if lml > best_lml:
                best, best_lml = gp, lml
        return best

    def to_dict(self) -> dict:
        return {"length": self.length, "signal": self.signal, "noise": self.noise}


# ---------------------------------------------------------------------- full error model
@dataclass
class ErrorModel:
    """e(c): where the cup lands minus where I sent it, both in the board frame."""

    a_xy: np.ndarray = field(default_factory=lambda: np.eye(2))
    b_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    z_plane: np.ndarray = field(default_factory=lambda: np.zeros(3))  # dz = p0*x + p1*y + p2
    gps: list[GP | None] = field(default_factory=lambda: [None, None, None])
    train_cmd: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    train_obs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    z_cmd: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    z_obs: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # --- fitting
    @staticmethod
    def fit(commanded: np.ndarray, observed_xy: np.ndarray, z_commanded: np.ndarray | None = None,
            observed_z: np.ndarray | None = None, use_gp: bool = True) -> ErrorModel:
        """commanded: (N, 3) board-frame commands; observed_xy: (N, 2) where the cup went.
        Optionally a separate set of probe touches with the height they made contact at."""
        m = ErrorModel()
        c = np.asarray(commanded, float)
        o = np.asarray(observed_xy, float)
        m.train_cmd = c
        m.train_obs = np.hstack([o, c[:, 2:3]])
        if len(c) >= 3:
            m.a_xy, m.b_xy = fit_affine(c[:, :2], o)
        else:
            m.b_xy = (o - c[:, :2]).mean(0)
        if use_gp and len(c) >= 6:
            res = o - m._affine(c[:, :2])
            m.gps[0] = GP.select(c[:, :2], res[:, 0])
            m.gps[1] = GP.select(c[:, :2], res[:, 1])
        if z_commanded is not None and observed_z is not None and len(z_commanded) >= 3:
            zc = np.asarray(z_commanded, float)
            dz = np.asarray(observed_z, float) - zc[:, 2]
            m.z_cmd, m.z_obs = zc, np.asarray(observed_z, float)
            x = np.hstack([zc[:, :2], np.ones((len(zc), 1))])
            m.z_plane, *_ = np.linalg.lstsq(x, dz, rcond=None)
            if use_gp and len(zc) >= 8:
                m.gps[2] = GP.select(zc[:, :2], dz - x @ m.z_plane)
        return m

    def _affine(self, xy: np.ndarray) -> np.ndarray:
        return xy @ self.a_xy.T + self.b_xy

    # --- prediction
    def error(self, c) -> np.ndarray:
        """Predicted landing error at command(s) c, shape (..., 3)."""
        c = np.atleast_2d(np.asarray(c, float))
        e = np.zeros_like(c)
        e[:, :2] = self._affine(c[:, :2]) - c[:, :2]
        for i in (0, 1):
            if self.gps[i] is not None:
                e[:, i] += self.gps[i].predict(c[:, :2])
        e[:, 2] = c[:, 0] * self.z_plane[0] + c[:, 1] * self.z_plane[1] + self.z_plane[2]
        if self.gps[2] is not None:
            e[:, 2] += self.gps[2].predict(c[:, :2])
        return e

    def std(self, c) -> np.ndarray:
        c = np.atleast_2d(np.asarray(c, float))
        out = np.zeros(len(c))
        for i in (0, 1):
            if self.gps[i] is not None:
                _, s = self.gps[i].predict(c[:, :2], return_std=True)
                out += s**2
        return np.sqrt(out)

    def command_for(self, p, iters: int = 6) -> np.ndarray:
        """Command that should land on p."""
        p = np.asarray(p, float)
        c = p.copy()
        for _ in range(iters):
            c = p - self.error(c)[0]
        return c

    def correction(self, p) -> np.ndarray:
        """Offset to add to a board-frame target (what ArmController expects)."""
        return self.command_for(p) - np.asarray(p, float)

    def suggest(self, candidates: np.ndarray, k: int = 4) -> np.ndarray:
        """Where to probe next: greedily the most uncertain candidate, pretending each
        pick has been measured before choosing the next (so picks spread out)."""
        cand = np.asarray(candidates, float)
        if self.gps[0] is None:
            # No GP yet: farthest-point sampling against the training commands.
            chosen = []
            pts = self.train_cmd[:, :2] if len(self.train_cmd) else np.zeros((0, 2))
            for _ in range(k):
                d = np.min(np.linalg.norm(cand[:, None, :2] - pts[None], axis=2), axis=1) if len(pts) else np.ones(len(cand))
                i = int(np.argmax(d))
                chosen.append(cand[i])
                pts = np.vstack([pts, cand[i, :2]])
            return np.array(chosen)
        gp = self.gps[0]
        x = gp.x.copy()
        chosen = []
        for _ in range(k):
            tmp = GP(gp.length, gp.signal, gp.noise).fit(x, np.zeros(len(x)))
            _, s = tmp.predict(cand[:, :2], return_std=True)
            i = int(np.argmax(s))
            chosen.append(cand[i])
            x = np.vstack([x, cand[i, :2]])
        return np.array(chosen)

    # --- persistence
    def to_dict(self) -> dict:
        return {
            "a_xy": self.a_xy.tolist(), "b_xy": self.b_xy.tolist(), "z_plane": list(map(float, self.z_plane)),
            "gps": [g.to_dict() if g else None for g in self.gps],
            "train_cmd": self.train_cmd.tolist(), "train_obs": self.train_obs.tolist(),
            "z_cmd": self.z_cmd.tolist(), "z_obs": self.z_obs.tolist(),
        }

    @staticmethod
    def from_dict(d: dict) -> ErrorModel:
        m = ErrorModel(np.array(d["a_xy"]), np.array(d["b_xy"]), np.array(d["z_plane"]))
        m.train_cmd = np.array(d["train_cmd"]).reshape(-1, 3)
        m.train_obs = np.array(d["train_obs"]).reshape(-1, 3)
        m.z_cmd = np.array(d.get("z_cmd", [])).reshape(-1, 3)
        m.z_obs = np.array(d.get("z_obs", []))
        res = m.train_obs[:, :2] - m._affine(m.train_cmd[:, :2])
        for i in (0, 1):
            g = d["gps"][i]
            if g is not None:
                m.gps[i] = GP(**g).fit(m.train_cmd[:, :2], res[:, i])
        if d["gps"][2] is not None and len(m.z_cmd):
            x = np.hstack([m.z_cmd[:, :2], np.ones((len(m.z_cmd), 1))])
            m.gps[2] = GP(**d["gps"][2]).fit(m.z_cmd[:, :2], (m.z_obs - m.z_cmd[:, 2]) - x @ m.z_plane)
        return m

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @staticmethod
    def load(path: str | Path) -> ErrorModel:
        return ErrorModel.from_dict(json.loads(Path(path).read_text()))
