"""Switching the suction on and off from the keyboard, and finding out whether the arm's
lamp socket can carry the pump and the valve.

Everything on that socket comes out of the arm's own 12 V supply. If it's too much, the
supply sags, and either the servos complain or the arm's computer restarts. I watch for all
of that while I switch it on and off thirty times.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ..arm.driver import RoArmM3
from ..arm.vacuum import Vacuum

# What the arm's computer says on its way up. Hearing any of it in the middle of a test
# means it has just restarted.
BOOT_LINES = ("rst:0x", "brownout", "roarm-m3 started", "power up the servos", "ets jul", "ets jun")


@dataclass
class ArmWatch:
    """Everything the arm says while I'm testing, sorted into what matters."""

    restarts: int = 0
    warnings: list[str] = field(default_factory=list)
    _last_boot: float = -1e9

    def line(self, text: str) -> None:
        low = text.lower()
        if any(b in low for b in BOOT_LINES):
            now = time.monotonic()
            if now - self._last_boot > 3.0:  # one restart prints several of these
                self.restarts += 1
            self._last_boot = now
        elif not text.startswith("{") and ("overcurrent" in low or "voltage" in low):
            self.warnings.append(text)
            print(f"  arm warning: {text}")


def watch(drv: RoArmM3 | None) -> ArmWatch:
    w = ArmWatch()
    if drv is not None and hasattr(drv.t, "on_line"):
        drv.t.on_line = w.line
    return w


def volts(drv: RoArmM3 | None) -> float | None:
    """The arm's supply, as it measures it. None if it doesn't say."""
    if drv is None:
        return None
    try:
        v = drv.feedback().voltage
    except TimeoutError:
        return None
    return v if v > 1.0 else None  # the meter on its board reads 0 when it isn't working


def say_volts(drv: RoArmM3 | None, when: str = "with the pump off") -> float | None:
    v = volts(drv)
    if drv is not None:
        print(f"arm supply {when}: {f'{v:.1f} V' if v is not None else 'the arm does not say'}")
    return v


def switch_on(drv, vac: Vacuum, ask: Callable[[str], str] = input) -> None:
    say_volts(drv)
    try:
        vac.grip()
        time.sleep(0.5)
        print("ON")
        say_volts(drv, "with the pump on")
        ask("press enter to switch it off ")
    finally:
        vac.release()
    print("off")


def pulse(drv, vac: Vacuum, seconds: float) -> None:
    try:
        vac.grip()
        print(f"ON for {seconds:g} s")
        time.sleep(seconds)
    finally:
        vac.release()
    print("off")


@dataclass
class Cycles:
    done: int
    idle: float | None
    lowest: float | None
    silent: int  # times the arm didn't answer
    restarts: int
    warnings: int

    @property
    def drop(self) -> float | None:
        return None if self.idle is None or self.lowest is None else self.idle - self.lowest

    @property
    def ok(self) -> bool:
        return not self.restarts and not self.warnings and self.silent < 2 and (self.drop is None or self.drop <= 1.0)


def cycles(drv: RoArmM3 | None, vac: Vacuum, n: int, on: float = 1.0, off: float = 0.6,
           watching: ArmWatch | None = None, sleep: Callable[[float], None] = time.sleep) -> Cycles:
    """n grips and releases, reading the supply all the way through."""
    w = watching or ArmWatch()
    idle = say_volts(drv)
    lowest, silent = idle, 0
    try:
        for i in range(1, n + 1):
            low = None
            vac.grip()
            for _ in range(5):
                sleep(on / 5)
                if drv is None:
                    continue
                try:
                    v = drv.feedback().voltage
                except TimeoutError:
                    silent += 1
                    continue
                if v > 1.0:
                    low = v if low is None else min(low, v)
            vac.release()
            sleep(off)
            if low is not None:
                lowest = low if lowest is None else min(lowest, low)
            print(f"  {i:3d}/{n}" + (f"  {low:.1f} V" if low is not None else "") + ("  RESTARTED" if w.restarts else ""))
            if w.restarts:
                break  # no need to put it through any more of that
    finally:
        vac.release()
    return Cycles(i if n else 0, idle, lowest, silent, w.restarts, len(w.warnings))


def verdict(c: Cycles, relay: bool, duty: int) -> str:
    if relay and c.idle is None:
        return f"VERDICT: {c.done} grips and releases on the relay. If it clicked and the pump ran every time, it's fine"
    supply = (f"lowest supply {c.lowest:.1f} V, {max(0.0, c.drop):.1f} V below idle" if c.drop is not None
              else "the arm doesn't report its supply voltage, so I went by restarts and warnings")
    if c.ok:
        return f"VERDICT: the arm stayed up ({supply})"
    why = []
    if c.restarts:
        why.append("the arm restarted")
    if c.silent >= 2 and not c.restarts:
        why.append(f"it didn't answer {c.silent} times")
    if c.warnings:
        why.append(f"{c.warnings} warnings")
    if c.drop is not None and c.drop > 1.0:
        why.append(f"the supply dropped {c.drop:.1f} V")
    try_next = ("try --duty 200" if duty > 200 else "use a USB relay with its own 12 V supply (--relay PORT)")
    return f"VERDICT: struggling ({', '.join(why)}). Next: {try_next}"
