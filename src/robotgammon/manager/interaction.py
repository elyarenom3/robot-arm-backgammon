"""Talking to the human: speech out, questions, and the buttons on the side screen.

Everything the manager says or asks goes through an Interaction, so the same manager
runs with a console, with the browser side screen plus TTS, or with a simulated
human that answers for itself.
"""

from __future__ import annotations

import abc
import queue
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field


@dataclass
class HumanEvent:
    """Something the human did outside the camera's view: pressed a button or said a word."""

    kind: str  # "double", "done", "resign", "take", "drop", "undo", "help", "pause", "resume"
    data: dict = field(default_factory=dict)


class Interaction(abc.ABC):
    paused: bool = False  # set by a "pause" from the screen or voice, cleared by "resume"

    @abc.abstractmethod
    def say(self, text: str, **meta) -> None:
        """Speak (or show) a line."""

    @abc.abstractmethod
    def ask(self, question: str, options: Sequence[str], timeout: float | None = None) -> str | None:
        """Ask and wait for one of `options` (None on timeout)."""

    def poll(self) -> HumanEvent | None:
        """Next pending event from the human, if any."""
        return None

    def push(self, event: HumanEvent) -> None:  # noqa: B027 - optional
        """Inject an event (from the UI server, the voice listener, a test)."""


class QueueInteraction(Interaction):
    """Events from anywhere (UI threads, voice) land in a queue; questions are answered
    by the next matching event or by an `answerer` callback."""

    def __init__(self, sink: Callable[[str, dict], None] | None = None,
                 answerer: Callable[[str, Sequence[str]], str | None] | None = None):
        self.events: queue.Queue[HumanEvent] = queue.Queue()
        self.sink = sink
        self.answerer = answerer
        self.transcript: list[tuple[str, str]] = []

    def say(self, text: str, **meta) -> None:
        self.transcript.append(("robot", text))
        if self.sink:
            self.sink("say", {"text": text, **meta})

    def ask(self, question: str, options: Sequence[str], timeout: float | None = None) -> str | None:
        self.transcript.append(("robot?", question))
        if self.sink:
            self.sink("ask", {"text": question, "options": list(options)})
        if self.answerer is not None:
            ans = self.answerer(question, options)
            self.transcript.append(("human", str(ans)))
            return ans
        try:
            while True:
                ev = self.events.get(timeout=timeout)
                if ev.kind in options:
                    self.transcript.append(("human", ev.kind))
                    return ev.kind
                if ev.kind == "answer" and ev.data.get("value") in options:
                    self.transcript.append(("human", ev.data["value"]))
                    return ev.data["value"]
        except queue.Empty:
            return None

    def poll(self) -> HumanEvent | None:
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None

    def push(self, event: HumanEvent) -> None:
        # Pause and resume act at once (the arm checks `paused` mid-move); they are
        # not queued behind whatever the manager is waiting for.
        if event.kind == "pause":
            self.paused = True
            return
        if event.kind == "resume":
            self.paused = False
            return
        self.events.put(event)


class ConsoleInteraction(QueueInteraction):
    def __init__(self, input_fn=input, print_fn=print):
        super().__init__()
        self.input_fn = input_fn
        self.print_fn = print_fn

    def say(self, text: str, **meta) -> None:
        super().say(text, **meta)
        self.print_fn(f"robot: {text}")

    def ask(self, question: str, options: Sequence[str], timeout: float | None = None) -> str | None:
        while True:
            ans = self.input_fn(f"robot: {question} [{'/'.join(options)}] ").strip().lower()
            if ans in options:
                return ans
