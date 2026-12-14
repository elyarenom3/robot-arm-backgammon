"""Table talk: short remarks about the game, the way a friendly opponent would make them.

The facts all come from an engine: how much equity the human's move gave up compared
with the best one, how the robot's winning chances moved, cube decisions. Templates turn
those into a sentence. That alone is fine and costs nothing.

Optionally an LLM rewrites the sentence with a bit more personality (ClaudeCommentary).
It only ever rephrases what the engine already decided; it is never asked who is
winning or what the right move was. It runs on a background thread so the game never
waits for it, and if it is slow, unavailable or declines, the template line is used.
"""

from __future__ import annotations

import concurrent.futures as cf
import random
import time
from collections.abc import Callable

from ..core.notation import format_play
from ..core.position import Position
from ..engine.base import CubeContext, Engine

Emit = Callable[..., None]

# Equity lost by a move, in cubeless points. These match the usual annotation
# thresholds: under 0.02 nobody would mind, 0.08 and up is a blunder.
FINE, DOUBTFUL, MISTAKE = 0.02, 0.04, 0.08

TEMPLATES = {
    "best": ["Exactly what I'd have played.", "Good move.", "That's the one.", "Nicely done."],
    "fine": ["Fine move.", "Reasonable.", "I might have gone {best}, but that's close."],
    "doubtful": ["Interesting. I'd have played {best}.", "Hmm, {best} looks a little better to me."],
    "mistake": ["I think {best} was better there.", "Ooh. {best} was the stronger play."],
    "blunder": ["That one hurts. {best} was quite a bit better.", "I'll take that gift. {best} was the move."],
    "swing_up": ["That roll helped me.", "Things are looking up.", "I like my position now."],
    "swing_down": ["Well rolled.", "That's annoying.", "You're making this hard."],
    "robot_double": ["I think I'm a favourite here."],
    "human_double_take": ["Bold. I'll play on."],
    "human_double_drop": ["You've got me there."],
    "robot_wins": ["Good game. Another?", "Thanks for the game. Rematch?"],
    "human_wins": ["Well played. You earned that.", "Good game. I want a rematch."],
}


class Commentator:
    def __init__(self, engine: Engine | None = None, emit: Emit | None = None, seed: int | None = None,
                 chattiness: float = 0.5, llm: ClaudeCommentary | None = None, stale_after: float = 8.0):
        self.engine = engine
        self.emit = emit
        self.rng = random.Random(seed)
        self.chattiness = chattiness
        self.llm = llm
        self.stale_after = stale_after
        self._pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="commentary") if llm else None
        self._last_win: float | None = None
        self.lines: list[str] = []

    def attach(self, manager) -> Commentator:
        manager.listeners.append(self.on_event)
        if self.emit is None:
            self.emit = manager.emit
        return self

    # ------------------------------------------------------------------ events
    def on_event(self, event: str, payload: dict) -> None:
        try:
            if event == "move" and payload.get("play"):
                if payload.get("by") == "human":
                    self._human_move(payload)
                else:
                    self._robot_move(payload)
            elif event == "double" and payload.get("by") == "robot":
                self._say("robot_double", payload)
            elif event == "take" and payload.get("by") == "robot":
                self._say("human_double_take", payload)
            elif event == "drop" and payload.get("by") == "robot":
                self._say("human_double_drop", payload)
            elif event == "game_over":
                self._last_win = None
                robot = payload.get("robot", "white")
                self._say("robot_wins" if payload.get("winner") == robot else "human_wins", payload)
        except Exception as e:  # commentary must never stop a game
            print(f"commentary error: {e}")

    def _human_move(self, payload: dict) -> None:
        if self.engine is None or "before" not in payload or "dice" not in payload:
            return
        robot = payload.get("robot", "white")
        human = "black" if robot == "white" else "white"
        bw, bb = payload["before"]
        before = {"white": bw, "black": bb}
        pos = Position(tuple(before[human]), tuple(before[robot]))
        after = payload.get("board") or {}
        ranked = self.engine.rank_plays(pos, tuple(payload["dice"]), CubeContext())
        if len(ranked) < 2:
            return
        chosen = next((m for m in ranked if list(m.play.result.me) == list(after.get(human, []))
                       and list(m.play.result.opp) == list(after.get(robot, []))), None)
        if chosen is None:
            return
        loss = float(ranked[0].equity - chosen.equity)
        best = format_play(ranked[0].play.submoves)
        if loss < 1e-6:
            kind = "best"
        elif loss < FINE:
            kind = "fine"
        elif loss < DOUBTFUL:
            kind = "doubtful"
        elif loss < MISTAKE:
            kind = "mistake"
        else:
            kind = "blunder"
        # Not every move needs a remark; mistakes always get one.
        if kind in ("best", "fine") and self.rng.random() > self.chattiness:
            return
        self._say(kind, payload, best=best, loss=round(loss, 3), played=payload["play"])

    def _robot_move(self, payload: dict) -> None:
        ranking = payload.get("ranking") or []
        if not ranking or ranking[0].get("win") is None:
            return
        win = float(ranking[0]["win"])
        prev, self._last_win = self._last_win, win
        if prev is None:
            return
        if win - prev > 0.15:
            self._say("swing_up", payload, win=round(win, 2), before=round(prev, 2))
        elif prev - win > 0.15:
            self._say("swing_down", payload, win=round(win, 2), before=round(prev, 2))

    # ------------------------------------------------------------------ output
    def _say(self, kind: str, payload: dict, **facts) -> None:
        draft = self.rng.choice(TEMPLATES[kind]).format(**facts)
        if self.llm is None or self._pool is None:
            self._out(draft)
            return
        t0 = time.time()
        context = {"kind": kind, **facts, "score": payload.get("score"), "cube": payload.get("cube"),
                   "recent": self.lines[-4:]}

        def work():
            line = self.llm.rewrite(draft, context)
            if time.time() - t0 > self.stale_after:
                return  # the game has moved on
            self._out(line or draft)

        self._pool.submit(work)

    def _out(self, text: str) -> None:
        self.lines.append(text)
        if self.emit is not None:
            self.emit("comment", text=text)


SYSTEM_PROMPT = """You are the voice of a robot arm that plays backgammon against a person sitting across the table.
You get one draft remark at a time, plus the facts behind it (which move was best, how much equity a move
gave up, winning chances). Rewrite the draft as one short spoken sentence: friendly, dry, a little playful,
never smug or mean. Keep every fact and every move exactly as given, add none of your own, and don't give
advice beyond what the draft says. No emojis, no stage directions, no quotation marks. Under 20 words.
Avoid repeating the recent lines you are shown."""


class ClaudeCommentary:
    """Rephrases a template line with Claude. Needs the `anthropic` package and
    credentials (`ant auth login`, or ANTHROPIC_API_KEY)."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", timeout: float = 10.0):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=1)
        self.model = model
        self.effort = effort

    def rewrite(self, draft: str, facts: dict) -> str | None:
        a = self.anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=2000,
                output_config={"effort": self.effort},
                # If a safety check declines (very unlikely for table talk), the API
                # retries on a fallback model in the same call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"Draft: {draft}\nFacts: {facts}"}],
            )
        except a.RateLimitError:
            return None
        except a.APIStatusError as e:
            print(f"commentary: API error {e.status_code}")
            return None
        except a.APIConnectionError:
            return None
        except a.AnthropicError as e:  # e.g. no credentials set up
            print(f"commentary: {e}")
            return None
        if response.stop_reason == "refusal":
            return None
        text = " ".join(b.text for b in response.content if b.type == "text").strip()
        return text.splitlines()[0].strip() if text else None
