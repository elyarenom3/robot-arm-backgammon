"""Speaking out loud, and listening for a few words.

The robot talks through whatever text-to-speech the machine has: `say` on a Mac,
espeak-ng or espeak on Linux (and the Raspberry Pi), pyttsx3 if installed. Speech runs
on its own thread so the arm never waits for a sentence to finish, and if lines pile
up the old ones are dropped: nobody wants to hear the commentary for three moves ago.

Listening is optional (vosk, offline): a small fixed vocabulary for the things a camera
can't see ("done", "double", "take", "drop", "pause", "resume"), turned into the same
events the side screen buttons send.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import time

from ..manager.interaction import HumanEvent, Interaction


class Speaker:
    SPOKEN = ("say", "comment", "ask", "help")

    def __init__(self, backend: str = "auto", voice: str | None = None, rate: int | None = None,
                 backlog: int = 2):
        self.backend = self._pick(backend)
        self.voice = voice
        self.rate = rate
        self.backlog = backlog
        self.q: queue.Queue[str | None] = queue.Queue()
        self.spoken: list[str] = []
        self._thread = threading.Thread(target=self._run, name="speaker", daemon=True)
        self._thread.start()
        self._tts = None
        self._last: tuple[str, float] = ("", 0.0)

    @staticmethod
    def _pick(backend: str) -> str:
        if backend != "auto":
            return backend
        for exe in ("say", "espeak-ng", "espeak"):
            if shutil.which(exe):
                return exe
        try:
            import pyttsx3  # noqa: F401

            return "pyttsx3"
        except ImportError:
            return "print"

    def listener(self, event: str, payload: dict) -> None:
        text = payload.get("text")
        if event not in self.SPOKEN or not text:
            return
        # A help request comes as "help" and then as the question that waits on it:
        # say it once.
        now = time.monotonic()
        if text == self._last[0] and now - self._last[1] < 10.0:
            return
        self._last = (text, now)
        self.speak(text)

    def speak(self, text: str) -> None:
        while self.q.qsize() >= self.backlog:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.q.put(text)

    def close(self) -> None:
        self.q.put(None)

    def _run(self) -> None:
        while True:
            text = self.q.get()
            if text is None:
                return
            try:
                self._speak_now(text)
                self.spoken.append(text)
            except Exception as e:  # a broken speaker should not stop the game
                print(f"speech failed ({self.backend}): {e}")

    def _speak_now(self, text: str) -> None:
        b = self.backend
        if b == "say":
            cmd = ["say"] + (["-v", self.voice] if self.voice else []) + (["-r", str(self.rate)] if self.rate else [])
            subprocess.run(cmd + [text], check=False)
        elif b in ("espeak-ng", "espeak"):
            cmd = [b] + (["-v", self.voice] if self.voice else []) + (["-s", str(self.rate)] if self.rate else [])
            subprocess.run(cmd + [text], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif b == "pyttsx3":
            if self._tts is None:
                import pyttsx3

                self._tts = pyttsx3.init()
                if self.rate:
                    self._tts.setProperty("rate", self.rate)
            self._tts.say(text)
            self._tts.runAndWait()
        elif b == "print":
            print(f"robot says: {text}")
        # "none": stay quiet


# Words I listen for, and what they mean. A fixed grammar keeps vosk accurate in a
# noisy room and means it can never hear anything else.
PHRASES = {
    "done": "done", "finished": "done", "your turn": "done", "go": "done",
    "double": "double", "i double": "double",
    "take": "take", "i take": "take", "accept": "take",
    "drop": "drop", "pass": "drop", "i pass": "drop",
    "pause": "pause", "stop": "pause", "wait": "pause",
    "resume": "resume", "carry on": "resume", "continue": "resume",
    "help": "help",
}


def phrase_to_event(text: str) -> HumanEvent | None:
    t = " ".join(text.lower().split())
    if t in PHRASES:
        return HumanEvent(PHRASES[t], {"heard": t})
    return None


class VoiceListener:
    """Offline speech recognition with vosk over the default microphone."""

    def __init__(self, interaction: Interaction, model_path: str, sample_rate: int = 16000):
        import sounddevice  # noqa: F401  (fail early if audio isn't available)
        import vosk

        self.interaction = interaction
        self.model = vosk.Model(model_path)
        self.sample_rate = sample_rate
        grammar = json.dumps(sorted(PHRASES) + ["[unk]"])
        self.rec = vosk.KaldiRecognizer(self.model, sample_rate, grammar)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="voice", daemon=True)

    def start(self) -> VoiceListener:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        import sounddevice as sd

        with sd.RawInputStream(samplerate=self.sample_rate, blocksize=4000, dtype="int16", channels=1) as stream:
            while not self._stop.is_set():
                data, _ = stream.read(4000)
                if self.rec.AcceptWaveform(bytes(data)):
                    text = json.loads(self.rec.Result()).get("text", "")
                    ev = phrase_to_event(text)
                    if ev is not None:
                        self.interaction.push(ev)
