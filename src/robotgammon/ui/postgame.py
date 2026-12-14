"""After every game: how well did the human play?

I replay the finished game with a reference engine, score each of the human's checker
decisions against its best play (eval/error_rate.py), and give back an approximate PR
for the game and the three most expensive slips. The side screen shows the whole thing
("report" event); out loud I only say the PR and the worst one, because nobody wants a
lecture straight after losing.

Scoring a game at 0-ply takes well under a second, at 2-ply a few seconds. It runs on
the game thread on purpose: the game is over, and the next one shouldn't start while
the report is still being worked out.
"""

from __future__ import annotations

from ..eval.error_rate import ErrorReport, score_game

# Below this loss a slip isn't worth mentioning out loud.
WORTH_SAYING = 0.04


def report_payload(rep: ErrorReport, k: int = 3) -> dict:
    slips = [d for d in rep.blunders(k) if d.loss > 1e-6]
    return {
        "pr": round(rep.approx_pr, 1),
        "memg": round(rep.error_rate_memg, 1),
        "decisions": rep.unforced,
        "blunders": [{"dice": list(d.dice), "played": d.chosen, "best": d.best, "loss": round(d.loss, 3),
                      "position_id": d.position_id} for d in slips],
    }


def spoken_summary(rep: ErrorReport) -> str:
    if rep.unforced == 0:
        return "No real decisions for you that game."
    text = f"Your PR that game was {rep.approx_pr:.1f} over {rep.unforced} decisions."
    worst = rep.blunders(1)
    if worst and worst[0].loss >= WORTH_SAYING:
        d = worst[0]
        text += f" The one I'd look at again: {d.dice[0]}-{d.dice[1]}, {d.best} instead of {d.chosen}."
    elif rep.approx_pr < 5:
        text += " Very clean."
    return text


class PostGameReport:
    def __init__(self, engine, k: int = 3, speak: bool = True):
        self.engine = engine
        self.k = k
        self.speak = speak
        self.manager = None
        self.reports: list[ErrorReport] = []

    def attach(self, manager) -> PostGameReport:
        self.manager = manager
        manager.listeners.append(self.on_event)
        return self

    def on_event(self, event: str, payload: dict) -> None:
        if event != "game_over" or self.manager is None or self.manager.game is None or self.engine is None:
            return
        try:
            rep = score_game(self.manager.game, self.engine, color=self.manager.human_color)
        except Exception as e:  # a report must never stop the next game
            print(f"post-game report failed: {e}")
            return
        self.reports.append(rep)
        data = report_payload(rep, self.k)
        data["game"] = len(self.reports)
        self.manager.emit("report", text=spoken_summary(rep), **data)
        if self.speak:
            self.manager.say(spoken_summary(rep))


__all__ = ["PostGameReport", "report_payload", "spoken_summary"]
