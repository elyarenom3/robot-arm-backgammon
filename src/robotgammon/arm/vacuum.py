"""Suction cup control.

The best version is a little Arduino board (hardware/firmware/vacuum/vacuum.ino) driving a
12 V pump, a 3-way vent valve and a pressure sensor, so I can both release cleanly
and *know* whether a checker is on the cup. The cheap version switches the pump from
the arm's own 12 V switched output (the one Waveshare wire to the optional lamp,
{"T":114,"led":0..255}); that has no valve and no sensor, so release relies on a
bleed hole and pick success can only be checked by the camera.
"""

from __future__ import annotations

import abc
import time

from .transport import Transport


class Vacuum(abc.ABC):
    has_sensor: bool = False
    #: Below this gauge pressure (kPa, negative = vacuum) I count the cup as sealed.
    seal_threshold: float = -20.0

    @abc.abstractmethod
    def grip(self) -> None:
        """Pump on, valve closed."""

    @abc.abstractmethod
    def release(self) -> None:
        """Pump off and vent so the checker drops straight away."""

    def pressure(self) -> float | None:
        return None

    def holding(self) -> bool | None:
        """True/False if I can tell from pressure, None if I can't."""
        p = self.pressure()
        return None if p is None else p < self.seal_threshold

    def wait_for_seal(self, timeout: float = 0.6, poll: float = 0.03) -> bool | None:
        if not self.has_sensor:
            return None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.holding():
                return True
            time.sleep(poll)
        return bool(self.holding())

    def close(self) -> None:  # noqa: B027 - optional
        """Release the hardware."""


class SerialVacuum(Vacuum):
    """Talks to firmware/vacuum/vacuum.ino: one-letter commands, one reply line each."""

    has_sensor = True

    def __init__(self, port: str, baudrate: int = 115200, vent_ms: int = 150):
        import serial

        self.ser = serial.Serial(port, baudrate, timeout=0.3)
        time.sleep(2.0)  # the Nano resets when the port opens
        self.ser.reset_input_buffer()
        self.vent_ms = vent_ms
        self._ask(f"T{vent_ms}")

    def _ask(self, cmd: str) -> str:
        self.ser.write((cmd + "\n").encode())
        return self.ser.readline().decode(errors="replace").strip()

    def grip(self) -> None:
        self._ask("G")

    def release(self) -> None:
        self._ask("D")

    def pressure(self) -> float | None:
        reply = self._ask("R")
        if reply.startswith("kPa="):
            return float(reply[4:])
        return None

    def close(self) -> None:
        self._ask("O")
        self.ser.close()


class ArmSwitchVacuum(Vacuum):
    """Pump on the arm's 12 V switched port (PWM via T:114). No valve, no sensor."""

    def __init__(self, transport: Transport, duty: int = 255, bleed_wait: float = 0.25):
        self.t = transport
        self.duty = duty
        self.bleed_wait = bleed_wait

    def grip(self) -> None:
        self.t.send({"T": 114, "led": int(self.duty)})

    def release(self) -> None:
        self.t.send({"T": 114, "led": 0})
        time.sleep(self.bleed_wait)


class SimVacuum(Vacuum):
    """State only; the simulated world decides what actually sticks to the cup."""

    has_sensor = True

    def __init__(self):
        self.on = False
        self.sealed = False
        self.events: list[str] = []

    def grip(self) -> None:
        self.on = True
        self.events.append("grip")

    def release(self) -> None:
        self.on = False
        self.sealed = False
        self.events.append("release")

    def pressure(self) -> float | None:
        return -45.0 if (self.on and self.sealed) else (-3.0 if self.on else 0.0)

    def wait_for_seal(self, timeout: float = 0.6, poll: float = 0.03) -> bool | None:
        return self.holding()
