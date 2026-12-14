"""The side screen: a small web page next to the board.

It shows the board as the robot believes it is, the dice and cube, what the robot
just said, how it rates its chances, and buttons for the things a camera can't see
(double, done, take, drop, resign, pause). Any browser on the same network works, so
an old tablet propped next to the table is the intended display.

Standard library only: a threaded HTTP server, server-sent events for updates, and
plain POSTs for button presses. Every manager event is forwarded as it happens.
"""

from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..manager.interaction import HumanEvent, Interaction

STATIC = Path(__file__).resolve().parent / "static"
_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png"}
ALLOWED_ACTIONS = {"double", "done", "take", "drop", "resign", "undo", "help", "pause", "resume", "answer"}


def _jsonable(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "name") and hasattr(x, "value"):  # enums
        return x.name.lower()
    if isinstance(x, (set, tuple)):
        return list(x)
    return str(x)


class SideScreen:
    def __init__(self, interaction: Interaction | None = None, host: str = "127.0.0.1", port: int = 8765,
                 history: int = 40):
        self.interaction = interaction
        self.host = host
        self.port = port
        self.state: dict = {}
        self.log: list[dict] = []
        self.history = history
        self._clients: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    # ------------------------------------------------------------------ manager side
    def publish(self, event: str, payload: dict) -> None:
        """A manager listener (and an Interaction sink): forward one event to every
        open page."""
        msg = {"event": event, **payload}
        with self._lock:
            for k in ("board", "score", "cube", "phase"):
                if k in payload:
                    self.state[k] = payload[k]
            if event in ("roll", "opening"):
                self.state["dice"] = payload.get("dice")
            if event == "move":
                self.state["dice"] = payload.get("dice", self.state.get("dice"))
                if payload.get("by") == "robot" and payload.get("ranking"):
                    self.state["ranking"] = payload["ranking"]
            if event == "report":
                self.state["report"] = {k: payload.get(k) for k in ("pr", "decisions", "blunders", "game")}
            if event == "ask":
                self.state["ask"] = {"text": payload.get("text"), "options": payload.get("options", [])}
            elif event in ("move", "take", "drop", "game_over"):
                self.state.pop("ask", None)
            if "robot" in payload:
                self.state["robot"] = payload["robot"]
            text = payload.get("text", "")
            if event in ("say", "ask", "help", "comment") and not (self.log and self.log[-1]["text"] == text):
                self.log.append({"event": event, "text": text})
                self.log = self.log[-self.history:]
            data = json.dumps(msg, default=_jsonable)
            for q in list(self._clients):
                q.put(data)

    def snapshot(self) -> dict:
        with self._lock:
            return {"state": dict(self.state), "log": list(self.log)}

    # ------------------------------------------------------------------ page side
    def handle_action(self, body: dict) -> tuple[int, dict]:
        kind = str(body.get("kind", ""))
        if kind not in ALLOWED_ACTIONS:
            return 400, {"error": f"unknown action {kind!r}"}
        if self.interaction is None:
            return 503, {"error": "nobody is listening"}
        data = {"value": str(body["value"])} if "value" in body else {}
        self.interaction.push(HumanEvent(kind, data))
        if kind == "answer":
            with self._lock:
                self.state.pop("ask", None)
        return 200, {"ok": True}

    def _handler(self):
        screen = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the console for the game
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/events":
                    return self._events()
                if path == "/state":
                    return self._send(200, json.dumps(screen.snapshot(), default=_jsonable).encode(), "application/json")
                name = "index.html" if path in ("/", "") else path.lstrip("/")
                f = (STATIC / name).resolve()
                if STATIC not in f.parents or not f.is_file():
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, f.read_bytes(), _TYPES.get(f.suffix, "application/octet-stream"))

            def do_POST(self):
                if self.path != "/action":
                    return self._send(404, b"not found", "text/plain")
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                except (ValueError, json.JSONDecodeError):
                    return self._send(400, b'{"error": "bad json"}', "application/json")
                code, out = screen.handle_action(body if isinstance(body, dict) else {})
                return self._send(code, json.dumps(out).encode(), "application/json")

            def _events(self):
                q: queue.Queue = queue.Queue()
                with screen._lock:
                    screen._clients.append(q)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    hello = json.dumps({"event": "hello", **screen.snapshot()}, default=_jsonable)
                    self.wfile.write(f"data: {hello}\n\n".encode())
                    self.wfile.flush()
                    while True:
                        try:
                            data = q.get(timeout=15)
                            self.wfile.write(f"data: {data}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with screen._lock:
                        if q in screen._clients:
                            screen._clients.remove(q)

        return Handler

    def start(self) -> SideScreen:
        self._server = ThreadingHTTPServer((self.host, self.port), self._handler())
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="side-screen", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
