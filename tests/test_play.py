import pytest
from conftest import needs_gnubg

from robotgammon.core import Color
from robotgammon.engine.simple import HeuristicEngine, RandomEngine
from robotgammon.eval.duel import duel
from robotgammon.eval.error_rate import score_game
from robotgammon.eval.stats import bootstrap_ci, chi_square_dice
from robotgammon.play import EnginePlayer, RandomDice, ScriptedDice, play_game, play_match
from robotgammon.play.terminal import TerminalPlayer
from robotgammon.records import MatchLog
from robotgammon.records.readers import read_sgf, replay


def test_engine_match_runs_to_completion_and_logs():
    log = MatchLog(length=3)
    m = play_match(3, EnginePlayer(HeuristicEngine()), EnginePlayer(RandomEngine(seed=1)), RandomDice(5), log)
    assert m.is_over()
    assert len(log.games) >= 1  # a doubled gammon can end a 3-pointer in one game
    for entry, pg in zip(log.games, read_sgf_from(log)):
        assert (replay(pg).white, replay(pg).black) == (entry.game.white, entry.game.black)


def read_sgf_from(log):
    from robotgammon.records import write_sgf

    return read_sgf(write_sgf(log))


def test_scripted_dice_are_replayed():
    d = ScriptedDice([(3, 1), (6, 6), (2, 1)])
    assert d.opening() == (3, 1)
    assert d.roll() == (6, 6)
    assert d.roll() == (2, 1)
    assert 1 <= d.roll()[0] <= 6  # falls back to random afterwards


def test_terminal_player_accepts_typed_moves():
    from robotgammon.core.match import MatchState

    # Human (Black) wins the opening roll 1-3 so the first input is a move with 3-1.
    inputs = iter(["24/22", "board", "8/5 6/5"] + ["r"] * 1000)
    out: list[str] = []
    human = TerminalPlayer(input_fn=lambda prompt="": next(inputs), print_fn=out.append)

    class StopAfterFirst(Exception):
        pass

    class Robot(EnginePlayer):
        def choose_play(self, game):
            raise StopAfterFirst

    with pytest.raises(StopAfterFirst):
        play_game(MatchState(length=1), Robot(HeuristicEngine()), human, ScriptedDice([(1, 3), (4, 2)]))
    assert any("not legal" in line for line in out)


def test_heuristic_beats_random_in_paired_duel():
    res = duel(HeuristicEngine(), RandomEngine(seed=3), games=40, seed=1, use_cube=False)
    assert res.games == 40
    assert res.ppg > 0.3
    assert "ppg" in res.summary()


def test_error_rate_against_itself_is_zero():
    eng = HeuristicEngine()
    log = MatchLog(length=0)
    play_match(0, EnginePlayer(eng), EnginePlayer(eng), RandomDice(2), log, use_cube=False)
    rep = score_game(log.games[0].game, eng, Color.WHITE)
    assert rep.unforced > 5
    assert rep.error_rate_memg == pytest.approx(0.0, abs=1e-9)


def test_bootstrap_and_chi_square():
    mean, lo, hi = bootstrap_ci([1, -1] * 50 + [1] * 10)
    assert lo < mean < hi
    fair = [1, 2, 3, 4, 5, 6] * 200
    chi2, p = chi_square_dice(fair)
    assert chi2 == pytest.approx(0.0) and p > 0.99
    loaded = [6] * 600 + [1, 2, 3, 4, 5] * 120
    assert chi_square_dice(loaded)[1] < 1e-6


@needs_gnubg
@pytest.mark.gnubg
def test_gnubg_scores_random_play_badly():
    from robotgammon.engine.gnubg_engine import GnubgEngine, GnubgSettings

    ref = GnubgEngine(GnubgSettings(checker_plies=0, cube_plies=0))
    log = MatchLog(length=0)
    play_match(0, EnginePlayer(RandomEngine(seed=4)), EnginePlayer(ref), RandomDice(9), log, use_cube=False)
    rand = score_game(log.games[0].game, ref, Color.WHITE)
    best = score_game(log.games[0].game, ref, Color.BLACK)
    assert rand.error_rate_memg > 20
    assert best.error_rate_memg == pytest.approx(0.0, abs=1e-6)


def test_a_finished_match_game_is_scored_from_its_starting_score():
    """Finishing the last game of a match moves the score past the match length. The
    scorer must replay the game at the score it was played at, or gnubg refuses the
    cube information (that broke the post-game report on 1-point matches)."""
    seen = []

    class Spy(HeuristicEngine):
        def rank_plays(self, pos, dice, ctx=None):
            seen.append(ctx)
            return super().rank_plays(pos, dice, ctx)

    log = MatchLog(length=1)
    eng = HeuristicEngine()
    m = play_match(1, EnginePlayer(eng), EnginePlayer(eng), RandomDice(3), log)
    assert m.is_over()
    game = log.games[0].game
    assert game.start == ((0, 0), False, False)
    score_game(game, Spy(), Color.BLACK)
    assert seen and all(c.my_score == 0 and c.opp_score == 0 for c in seen)


def test_wilson_interval():
    from robotgammon.eval.stats import wilson_ci

    p, lo, hi = wilson_ci(40, 50)
    assert p == pytest.approx(0.8) and lo == pytest.approx(0.670, abs=2e-3) and hi == pytest.approx(0.888, abs=2e-3)
    assert wilson_ci(50, 50)[1] > 0.9 and wilson_ci(50, 50)[2] == pytest.approx(1.0)
    assert wilson_ci(0, 50)[1] == pytest.approx(0.0)
