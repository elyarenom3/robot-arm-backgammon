import random

import pytest
from conftest import needs_gnubg

from robotgammon.core import Color
from robotgammon.core.game import Game
from robotgammon.core.match import MatchState
from robotgammon.records import MatchLog, write_mat, write_sgf
from robotgammon.records.readers import read_mat, read_sgf, replay


def random_match(seed: int, length: int = 3, double_prob: float = 0.03) -> MatchLog:
    rng = random.Random(seed)
    log = MatchLog(length=length, white_name="robot", black_name="human")
    match = MatchState(length=length)
    while not match.is_over():
        g = Game(match=match)
        log.start_game(g)
        while not g.opening_roll(rng.randint(1, 6), rng.randint(1, 6)):
            pass
        g.play(rng.choice(g.legal_plays()))
        while not g.is_over:
            if match.doubling_allowed() and g.cube.can_double(g.turn) and rng.random() < double_prob:
                g.double()
                if rng.random() < 0.7:
                    g.take()
                else:
                    g.drop()
                    break
            g.roll(rng.randint(1, 6), rng.randint(1, 6))
            g.play(rng.choice(g.legal_plays()))
    return log


def test_sgf_roundtrip_through_my_reader():
    log = random_match(1)
    parsed = read_sgf(write_sgf(log))
    assert len(parsed) == len(log.games)
    for entry, pg in zip(log.games, parsed):
        g2 = replay(pg)
        assert (g2.white, g2.black) == (entry.game.white, entry.game.black)
        assert pg.winner is entry.game.winner and pg.points == entry.game.points
        assert pg.crawford == entry.crawford


def test_mat_roundtrip_through_my_reader():
    log = random_match(2)
    parsed = read_mat(write_mat(log))
    assert len(parsed) == len(log.games)
    for entry, pg in zip(log.games, parsed):
        g2 = replay(pg)
        assert (g2.white, g2.black) == (entry.game.white, entry.game.black)
        assert pg.winner is entry.game.winner and pg.points == entry.game.points
        assert pg.score_before == entry.score_before


def test_save_writes_both_files(tmp_path):
    log = random_match(3, length=1)
    sgf, mat = log.save(tmp_path)
    assert sgf.read_text().startswith("(;FF[4]GM[6]")
    assert "1 point match" in mat.read_text()


@needs_gnubg
@pytest.mark.gnubg
def test_gnubg_imports_my_mat(gnubg_module, tmp_path):
    g = gnubg_module
    for seed in (4, 5):
        log = random_match(seed)
        path = tmp_path / f"m{seed}.mat"
        path.write_text(write_mat(log))
        g.command(f"import mat {path}")
        m = g.match(analysis=False, boards=False, statistics=False, verbose=False)
        assert m["match-info"]["match-length"] == log.length
        assert len(m["games"]) == len(log.games)
        for entry, gg in zip(log.games, m["games"]):
            theirs = [
                # gnubg sorts the steps of a move on import, so I compare them sorted.
                (a["player"], tuple(a["dice"]), sorted(tuple(x) for x in a["move"]))
                for a in gg["game"]
                if a["action"] == "move"
            ]
            ours = []
            for a in entry.game.actions:
                if a.kind.value == "move":
                    who = "X" if a.color is Color.WHITE else "O"
                    steps = sorted((s.src, s.dst) for s in a.play.submoves)
                    ours.append((who, a.dice, steps))
            assert ours == theirs
            assert gg["info"]["score-X"] == entry.score_before[0]
            assert gg["info"]["score-O"] == entry.score_before[1]


@needs_gnubg
@pytest.mark.gnubg
def test_my_readers_agree_with_gnubg_exports(gnubg_module, tmp_path):
    g = gnubg_module
    for p in (0, 1):
        g.command(f"set player {p} gnubg")
        g.command(f"set player {p} chequerplay evaluation plies 0")
        g.command(f"set player {p} cubedecision evaluation plies 0")
    g.command("set display off")
    g.command("set seed 11")
    g.command("new match 3")
    g.command(f"save match {tmp_path / 'x.sgf'}")
    g.command(f"export match mat {tmp_path / 'x.mat'}")
    for p in (0, 1):
        g.command(f"set player {p} human")
    from_sgf = read_sgf((tmp_path / "x.sgf").read_text())
    from_mat = read_mat((tmp_path / "x.mat").read_text())
    assert len(from_sgf) == len(from_mat) >= 1
    for a, b in zip(from_sgf, from_mat):
        assert [(x.color, x.kind, x.dice, x.steps) for x in a.actions] == [
            (x.color, x.kind, x.dice, x.steps) for x in b.actions
        ]
        # Every move gnubg made must be legal under my rules.
        replay(a)
