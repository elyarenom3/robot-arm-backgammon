"""Load configs/rig.yaml into plain dataclasses (with a local override file merged on top)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "rig.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class RigConfig:
    raw: dict = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path | None = None, override: str | Path | None = None) -> RigConfig:
        p = Path(path) if path else DEFAULT_PATH
        data = yaml.safe_load(p.read_text())
        # I keep machine-specific bits (serial port, camera ids) in configs/local.yaml.
        local = Path(override) if override else p.parent / "local.yaml"
        if local.exists():
            data = _merge(data, yaml.safe_load(local.read_text()) or {})
        return RigConfig(data)

    def __getitem__(self, key: str):
        return self.raw[key]

    def get(self, dotted: str, default=None):
        cur = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur
