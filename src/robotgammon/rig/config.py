"""Load configs/rig.yaml into plain dataclasses (with a local override file merged on top)."""

from __future__ import annotations

import copy
import os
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


class RigSetupError(RuntimeError):
    """Something about the rig that has to be put right before I can carry on. The
    message is for a person: it says what, and what to do about it."""


class ConfigError(RigSetupError, ValueError):
    """Something in my settings can't be right. Says which one, and why."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check(default, value, path: str, where: str) -> None:
    """An override has to be the same sort of thing as what it replaces. Catching that
    here beats a ValueError from somewhere deep in the arm code, or a board a point wide."""
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: {path} should be a section with settings under it, not {value!r}")
        for k, v in value.items():
            if k in default:
                _check(default[k], v, f"{path}.{k}" if path else str(k), where)
    elif isinstance(default, list):
        if value is None:
            return
        if not isinstance(value, list) or len(value) != len(default):
            raise ConfigError(f"{where}: {path} should be a list of {len(default)} like {default}, not {value!r}")
        for i, (d, v) in enumerate(zip(default, value)):
            _check(d, v, f"{path}[{i}]", where)
    elif _is_number(default) and not _is_number(value) and path not in _NOT_ALWAYS_A_NUMBER:
        hint = " (you still have to fill that one in)" if isinstance(value, str) and "FILL" in value.upper() else ""
        raise ConfigError(f"{where}: {path} should be a number, not {value!r}{hint}")


# A camera can be a path or a stream address, and these two can be switched off with null.
_NOT_ALWAYS_A_NUMBER = {"cameras.overhead.device", "cameras.wrist.device", "cameras.overhead.exposure",
                        "cameras.overhead.focus"}


@dataclass
class RigConfig:
    raw: dict = field(default_factory=dict)
    local: dict = field(default_factory=dict)  # just the overrides

    @staticmethod
    def load(path: str | Path | None = None, override: str | Path | None = None) -> RigConfig:
        """configs/rig.yaml with my own measurements (configs/local.yaml) on top.

        ROBOTGAMMON_LOCAL=0 leaves local.yaml out unless it's asked for by name: the
        tests run against the rig in the repo, whatever I've measured on mine."""
        p = Path(path) if path else DEFAULT_PATH
        data = yaml.safe_load(p.read_text())
        local = Path(override) if override else p.parent / "local.yaml"
        if override and not local.exists():
            raise ConfigError(f"there's no settings file at {local}")
        if local.exists() and (override or os.environ.get("ROBOTGAMMON_LOCAL", "1") != "0"):
            try:
                over = yaml.safe_load(local.read_text()) or {}
            except yaml.YAMLError as e:
                raise ConfigError(f"{local}: I can't read this as YAML ({' '.join(str(e).split())})") from e
            _check(data, over, "", str(local))
            return RigConfig(_merge(data, over), over)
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
