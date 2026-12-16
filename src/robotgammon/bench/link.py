"""Connecting to the arm (and the relay) for the bench scripts."""

from __future__ import annotations

from pathlib import Path

import yaml

from ..arm.driver import RoArmM3
from ..arm.vacuum import Vacuum
from ..rig.config import DEFAULT_PATH, ConfigError, RigConfig, RigSetupError
from ..rig.live import connect_arm, connect_vacuum


def bench_config(local: str | Path = "configs/local.yaml") -> RigConfig:
    """My settings if they can be read. Half filled in is normal at this point: these
    scripts are where the missing numbers come from."""
    path = Path(local)
    try:
        return RigConfig.load(override=path if path.exists() else None)
    except ConfigError as e:
        print(f"({e}. Going by configs/rig.yaml for now)")
        return RigConfig(yaml.safe_load(DEFAULT_PATH.read_text()))


def connect(port: str | None, relay: str | None, cfg: RigConfig, duty: int | None = None,
            need_arm: bool = True) -> tuple[RoArmM3 | None, Vacuum]:
    """The arm on `port` (found by itself if None) and the suction, switched off: on the
    arm's lamp socket, or on a relay if I'm given one."""
    if duty is not None:
        if not 0 <= duty <= 255:
            raise RigSetupError("--duty goes from 0 to 255")
        cfg.raw.setdefault("vacuum", {})["duty"] = duty
    transport = drv = None
    if need_arm:
        transport, drv = connect_arm(f"serial:{port}" if port else "auto")
    return drv, connect_vacuum(f"relay:{relay}" if relay else "arm", transport, cfg)
