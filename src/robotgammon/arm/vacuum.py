"""Suction cup control.

My hand is a 12 V diaphragm pump and a 12 V 3-way valve wired side by side, so one switch
works both: on, the pump pulls through the cup; off, the valve opens the cup to the room
and the checker drops at once. Two things can be that switch:

  ArmSwitchVacuum   the arm's own 12 V lamp socket, {"T":114,"led":0..255}. No extra boards.
  RelayVacuum       a USB relay with its own 12 V supply, if the socket can't carry the pump.

Neither can feel whether the cup has sealed, so I give the pump and the valve fixed times
(vacuum.grip_wait and vacuum.release_wait in the config) and let the camera say afterwards
whether the checker came along.

SerialVacuum is the fancier version: an Arduino Nano (hardware/firmware/vacuum/vacuum.ino)
with a pressure sensor in the line, which *knows* when it has hold of something.
"""

from __future__ import annotations

import abc
import time

from .protocol import cmd_lamp
from .transport import Transport


class Vacuum(abc.ABC):
    has_sensor: bool = False
    #: Below this gauge pressure (kPa, negative = vacuum) I count the cup as sealed.
    seal_threshold: float = -20.0
    # With no sensor to ask, how long I give it (seconds) between switching on and
    # lifting, and between switching off and moving away. The Manipulator does the
    # waiting, on the arm's clock.
    grip_wait: float = 0.0
    release_wait: float = 0.0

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
        # An answer that came too late for the last question isn't the answer to this one.
        self.ser.reset_input_buffer()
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
    """Pump and valve on the arm's 12 V lamp socket (PWM via T:114). No sensor."""

    def __init__(self, transport: Transport, duty: int = 255, grip_wait: float = 0.3, release_wait: float = 0.25):
        self.t = transport
        self.duty = int(duty)
        self.grip_wait = float(grip_wait)
        self.release_wait = float(release_wait)

    def grip(self) -> None:
        self.t.send(cmd_lamp(self.duty))

    def release(self) -> None:
        self.t.send(cmd_lamp(0))

    def close(self) -> None:
        self.release()  # the socket stays on until somebody says otherwise


class RelayVacuum(Vacuum):
    """Pump and valve on a one-channel USB relay (the "LCUS-1" kind, with a CH340 chip).
    Four bytes a command: A0, channel, on or off, and the sum of the first three."""

    ON = bytes([0xA0, 0x01, 0x01, 0xA2])
    OFF = bytes([0xA0, 0x01, 0x00, 0xA1])

    def __init__(self, port, grip_wait: float = 0.3, release_wait: float = 0.25):
        """port: a device name, or anything with write() and close()."""
        if isinstance(port, str):
            import serial

            port = serial.Serial(port, 9600, timeout=0.3)
            time.sleep(0.1)
        self.ser = port
        self.grip_wait = float(grip_wait)
        self.release_wait = float(release_wait)

    def grip(self) -> None:
        self.ser.write(self.ON)

    def release(self) -> None:
        self.ser.write(self.OFF)

    def close(self) -> None:
        self.release()
        if hasattr(self.ser, "flush"):
            self.ser.flush()
        self.ser.close()


class SimVacuum(Vacuum):
    """State only; the simulated world decides what actually sticks to the cup."""

    def __init__(self, sensor: bool = True):
        self.has_sensor = sensor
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
        if not self.has_sensor:
            return None
        return -45.0 if (self.on and self.sealed) else (-3.0 if self.on else 0.0)

    def wait_for_seal(self, timeout: float = 0.6, poll: float = 0.03) -> bool | None:
        return self.holding()
