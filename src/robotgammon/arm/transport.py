"""Links to the arm: USB serial, Wi-Fi (HTTP + WebSocket) and a scripted mock for tests.

Serial details that bit other people and that I handle here:
  * the system raises RTS and DTR as it opens the port, and RTS up with DTR down is the
    ESP32's reset. pyserial drops DTR first, so I have it keep DTR up until RTS is down.
    A reset isn't harmless: the arm goes back to its power-on pose;
  * only one process may own the port: a second reader corrupts the JSON stream;
  * the arm also prints non-JSON lines (warnings, ESP-NOW chatter), so replies are
    matched by their "T" type;
  * some replies contain bytes that are not valid UTF-8 or JSON control characters, so
    I decode with errors="replace" and parse with strict=False.
Over Wi-Fi an HTTP query only returns {"ok":1}; the actual reply arrives on the
WebSocket at ws://<ip>/ws.
"""

from __future__ import annotations

import abc
import json
import queue
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable

from .protocol import encode


class Transport(abc.ABC):
    heard = False  # has the arm said anything at all, answer or not?

    @abc.abstractmethod
    def send(self, cmd: dict) -> None: ...

    @abc.abstractmethod
    def query(self, cmd: dict, reply_type: int, timeout: float = 1.0) -> dict: ...

    def close(self) -> None:  # noqa: B027 - optional
        """Release the link."""


class SerialTransport(Transport):
    def __init__(self, port: str, baudrate: int = 115200, on_line: Callable[[str], None] | None = None):
        import serial  # pyserial, optional dependency

        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baudrate
        self.ser.timeout = 0.05
        self.ser.rts = False
        self.ser.dtr = True
        self.ser.open()
        self.ser.dtr = False
        time.sleep(0.2)
        self.ser.reset_input_buffer()
        self.replies: queue.Queue[str] = queue.Queue()
        self.warnings: list[str] = []
        self.on_line = on_line
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        buf = b""
        while self._running:
            try:
                chunk = self.ser.read(self.ser.in_waiting or 1)
            except Exception:  # port closed under us
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                self.heard = True
                if self.on_line:
                    self.on_line(line)
                if line.startswith("{"):
                    self.replies.put(line)
                elif "overcurrent" in line or "voltage" in line:
                    self.warnings.append(line)

    def send(self, cmd: dict) -> None:
        with self._lock:
            self.ser.write(encode(cmd))

    def query(self, cmd: dict, reply_type: int, timeout: float = 1.0) -> dict:
        while not self.replies.empty():
            try:
                self.replies.get_nowait()
            except queue.Empty:
                break
        self.send(cmd)
        prefix = f'{{"T":{reply_type}'
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self.replies.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                break
            if line.replace(" ", "").startswith(prefix):
                return json.loads(line, strict=False)
        raise TimeoutError(f"no T:{reply_type} reply on {self.ser.port}")

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.ser.close()


class WifiTransport(Transport):
    def __init__(self, host: str, quiet: float = 0.06):
        from websockets.sync.client import connect  # optional dependency

        self.host = host
        self.quiet = quiet
        self.ws = connect(f"ws://{host}/ws", open_timeout=5, ping_interval=None)

    def send(self, cmd: dict) -> None:
        url = f"http://{self.host}/js?json=" + urllib.parse.quote(json.dumps(cmd))
        urllib.request.urlopen(url, timeout=2).read()

    def _recv(self, timeout: float) -> str | None:
        try:
            msg = self.ws.recv(timeout=timeout, decode=False)
        except TimeoutError:
            return None
        return msg.decode(errors="replace") if isinstance(msg, bytes) else msg

    def query(self, cmd: dict, reply_type: int, timeout: float = 1.0) -> dict:
        # After every command the arm rebroadcasts its last report, so I drain the
        # backlog, send, and keep the *last* matching reply once the link goes quiet.
        prefix = f'{{"T":{reply_type}'
        for _ in range(2):
            while self._recv(0) is not None:
                pass
            self.send(cmd)
            reply, last, deadline = None, 0.0, time.time() + timeout
            while time.time() < deadline:
                wait = last + self.quiet - time.time() if reply else deadline - time.time()
                if reply and wait <= 0:
                    break
                msg = self._recv(max(0.005, wait))
                if msg and msg.replace(" ", "").startswith(prefix):
                    reply, last = msg, time.time()
            if reply is not None:
                return json.loads(reply, strict=False)
        raise TimeoutError(f"no T:{reply_type} reply from {self.host}")

    def close(self) -> None:
        self.ws.close()


class MockTransport(Transport):
    """Records what was sent and answers queries from a callback. For tests."""

    def __init__(self, responder: Callable[[dict], dict] | None = None):
        self.sent: list[dict] = []
        self.responder = responder or (lambda cmd: {"T": 1051, "x": 0, "y": 0, "z": 0, "tit": 0})

    def send(self, cmd: dict) -> None:
        self.sent.append(cmd)

    def query(self, cmd: dict, reply_type: int, timeout: float = 1.0) -> dict:
        self.sent.append(cmd)
        return self.responder(cmd)


def answers(t: Transport, tries: int = 3, startup: float = 15.0) -> bool:
    """Is the arm on the other end? If it's talking but not answering, it's still starting
    up (it moves to its power-on pose before it listens), so I give it longer."""
    deadline = time.monotonic() + startup
    asked = 0
    while asked < tries or (t.heard and time.monotonic() < deadline):
        asked += 1
        try:
            t.query({"T": 105}, 1051)
            return True
        except TimeoutError:
            continue
    return False


def find_arm_port(baudrate: int = 115200) -> str:
    """The driver board has two USB-C ports with the same CP210x chip; ask each one."""
    from serial.tools import list_ports

    for p in list_ports.comports():
        if "CP210" not in (p.description or "") and p.vid != 0x10C4:
            continue
        try:
            t = SerialTransport(p.device, baudrate)
            try:
                if answers(t):
                    return p.device
            finally:
                t.close()
        except Exception:
            continue
    raise RuntimeError("RoArm-M3 not found on USB: check the 12 V switch and use the port that talks to the arm")
