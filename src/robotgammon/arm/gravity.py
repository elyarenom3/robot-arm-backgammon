"""Gravity sag compensation.

With the tool pointing down the tip settles a few millimetres below where it was told
to go (2.5-4.2 mm measured on one RoArm-M3), and the sag grows with reach because the
shoulder and elbow servos hold against a longer lever. I model the vertical error as
linear in the horizontal lever arms of the elbow, wrist and tool tip about the
shoulder, fit it from probe data, and add the predicted sag to commanded heights.

Doing this in Cartesian space on the host keeps the stock firmware; a joint-space
feed-forward in firmware would be cleaner, but this is what I can do without a reflash.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import ArmKinematics


@dataclass
class GravityModel:
    coef: np.ndarray = field(default_factory=lambda: np.zeros(4))  # [elbow, wrist, tip, constant]
    # About the fit itself, when I've just made one (mm): what's left over, and how much
    # more the arm sags at its worst than at its best.
    residual: float = 0.0
    spread: float = 0.0

    def features(self, kin: ArmKinematics, x: float, y: float, z: float, pitch: float) -> np.ndarray | None:
        j = kin.ik(x, y, z, pitch)
        if j is None:
            return None
        lev = kin.gravity_levers(j["shoulder"], j["elbow"], j["wrist"]) / 100.0
        return np.append(lev, 1.0)

    def sag(self, kin: ArmKinematics, x: float, y: float, z: float, pitch: float) -> float:
        """Predicted downward error (mm, positive = lands low) at this commanded pose."""
        f = self.features(kin, x, y, z, pitch)
        return 0.0 if f is None else float(f @ self.coef)

    def compensate(self, kin: ArmKinematics, x: float, y: float, z: float, pitch: float) -> float:
        """Height to command so the tip lands at z."""
        return z + self.sag(kin, x, y, z, pitch)

    @staticmethod
    def fit(kin: ArmKinematics, commanded: np.ndarray, measured_z: np.ndarray, ridge: float = 1e-3) -> GravityModel:
        """commanded: (N, 4) x, y, z, pitch; measured_z: (N,) where the tip actually was."""
        feats, errs = [], []
        for (x, y, z, p), mz in zip(commanded, measured_z):
            f = GravityModel().features(kin, x, y, z, p)
            if f is not None:
                feats.append(f)
                errs.append(z - mz)  # positive when the tip ended low
        a = np.array(feats)
        b = np.array(errs)
        coef = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ b)
        return GravityModel(coef)

    def to_dict(self) -> dict:
        return {"coef": self.coef.tolist()}

    @staticmethod
    def from_dict(d: dict) -> GravityModel:
        return GravityModel(np.array(d["coef"], float))
