import json
import urllib.error
import urllib.request

import pytest

from robotgammon.core.moves import legal_plays
from robotgammon.core.position import INITIAL_SIDE, Position
from robotgammon.engine.simple import HeuristicEngine
from robotgammon.manager.interaction import QueueInteraction
from robotgammon.ui.commentary import Commentator
from robotgammon.ui.server import SideScreen
from robotgammon.ui.speech import Speaker, phrase_to_event


@pytest.fixture()
def screen():
    io = QueueInteraction()
    ui = SideScreen(io, port=0).start()
    yield ui, io
    ui.stop()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


def test_side_screen_state_actions_and_events(screen):
    ui, io = screen
    board = {"white": list(INITIAL_SIDE), "black": list(INITIAL_SIDE)}
    ui.publish("say", {"text": "Let's play.", "board": board, "phase": "setup", "robot": "white"})
    ui.publish("ask", {"text": "Take or drop?", "options": ["take", "drop"]})
    st = json.loads(urllib.request.urlopen(ui.url + "state", timeout=5).read())
    assert st["state"]["board"] == board and st["state"]["ask"]["options"] == ["take", "drop"]
    assert [entry["text"] for entry in st["log"]] == ["Let's play.", "Take or drop?"]

    assert _post(ui.url + "action", {"kind": "answer", "value": "take"}) == {"ok": True}
    assert io.ask("Take or drop?", ["take", "drop"], timeout=1) == "take"
    _post(ui.url + "action", {"kind": "double"})
    assert io.poll().kind == "double"
    with pytest.raises(urllib.error.HTTPError):
        _post(ui.url + "action", {"kind": "format the disk"})
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(ui.url + "../server.py", timeout=5)
    assert b"<svg" in urllib.request.urlopen(ui.url, timeout=5).read()

    stream = urllib.request.urlopen(ui.url + "events", timeout=5)
    hello = json.loads(stream.readline().decode()[len("data: "):])
    assert hello["event"] == "hello" and hello["state"]["board"] == board
    ui.publish("roll", {"by": "human", "dice": [6, 5]})
    stream.readline()  # blank line after the hello event
    msg = json.loads(stream.readline().decode()[len("data: "):])
    assert msg["event"] == "roll" and msg["dice"] == [6, 5]


def _human_move_event(play, dice):
    pos = Position(INITIAL_SIDE, INITIAL_SIDE)
    r = play.result
    from robotgammon.core.notation import format_play

    # robot white, human black: the human's side is r.me
    return {"by": "human", "play": format_play(play.submoves), "dice": list(dice), "robot": "white",
            "before": [list(pos.opp), list(pos.me)], "board": {"white": list(r.opp), "black": list(r.me)}}


def test_commentary_judges_moves_by_equity_lost():
    engine = HeuristicEngine()
    said = []
    c = Commentator(engine, emit=lambda ev, text: said.append(text), seed=0, chattiness=1.0)
    pos = Position(INITIAL_SIDE, INITIAL_SIDE)
    ranked = engine.rank_plays(pos, (6, 5))
    best, worst = ranked[0], ranked[-1]
    assert best.equity - worst.equity > 0.08
    c.on_event("move", _human_move_event(best.play, (6, 5)))
    c.on_event("move", _human_move_event(worst.play, (6, 5)))
    assert len(said) == 2
    from robotgammon.core.notation import format_play

    assert format_play(best.play.submoves) in said[1]  # the remark names the better move
    assert len(legal_plays(pos, 6, 5)) == len(ranked)


def test_voice_phrases_and_quiet_speaker():
    assert phrase_to_event("I  Take").kind == "take"
    assert phrase_to_event("finished").kind == "done"
    assert phrase_to_event("the weather is nice") is None
    s = Speaker(backend="none", backlog=2)
    for i in range(10):
        s.listener("say", {"text": f"line {i}"})
    s.listener("move", {"text": "not spoken"})
    s.close()
    s._thread.join(timeout=5)
    assert "not spoken" not in s.spoken and s.spoken[-1] == "line 9"
