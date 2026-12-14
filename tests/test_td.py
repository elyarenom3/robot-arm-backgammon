import numpy as np
import pytest
from conftest import needs_gnubg, needs_numba, needs_torch

pytestmark = [needs_torch, needs_numba]


def test_encoding_shapes_and_values():
    from robotgammon.core import Position
    from robotgammon.td.encoding import encode_rows, encode_rows_torch
    from robotgammon.td.fastmoves import to_row

    row = to_row(Position.initial().me, Position.initial().opp)[None, :]
    x = encode_rows(row)
    assert x.shape == (1, 196)
    # My 6-point has 5 checkers: units 1,1,1,(5-3)/2 = 1.
    assert list(x[0, 5 * 4 : 5 * 4 + 4]) == [1, 1, 1, 1]
    # My 24-point has 2: units 1,1,0,0.
    assert list(x[0, 23 * 4 : 23 * 4 + 4]) == [1, 1, 0, 0]
    import torch

    assert np.allclose(encode_rows_torch(torch.from_numpy(row)).numpy(), x)


def test_net_outputs_are_consistent():
    import torch

    from robotgammon.td.net import ProbNet, equity, flip

    net = ProbNet((32, 32))
    p = net(torch.randn(64, 196))
    assert torch.all(p[:, 1] <= p[:, 0] + 1e-6) and torch.all(p[:, 2] <= p[:, 1] + 1e-6)
    assert torch.all(p[:, 3] <= 1 - p[:, 0] + 1e-6) and torch.all(p[:, 4] <= p[:, 3] + 1e-6)
    assert torch.allclose(equity(flip(p)), -equity(p), atol=1e-6)


def test_trainer_smoke_sampled_and_exact(tmp_path):
    from robotgammon.td.trainer import TrainConfig, Trainer

    for backup in ("sampled", "exact"):
        cfg = TrainConfig(hidden=(32,), rounds=2, games_per_round=8, backup=backup, out_dir=str(tmp_path / backup), batch_size=256)
        tr = Trainer(cfg)
        tr.run(log_fn=lambda info: None)
        assert (tmp_path / backup / "last.pt").exists()
        assert tr.round == 2


def test_exact_target_is_exact_for_one_checker_left():
    """A lone checker on my 1-point bears off with any roll: the target is a sure win."""
    from robotgammon.core import Position
    from robotgammon.td.fastmoves import to_row
    from robotgammon.td.trainer import TrainConfig, Trainer

    tr = Trainer(TrainConfig(hidden=(16,)))
    pos = Position.from_points({1: 1}, {6: 10})
    t = tr.exact_targets(to_row(pos.me, pos.opp)[None, :])
    assert t[0, 0] == pytest.approx(1.0)
    # The opponent still has one checker in my home board: gammon and backgammon.
    pos = Position.from_points({1: 1}, {20: 15})
    t = tr.exact_targets(to_row(pos.me, pos.opp)[None, :])
    assert t[0, 0] == pytest.approx(1.0) and t[0, 1] == pytest.approx(1.0) and t[0, 2] == pytest.approx(1.0)


def test_net_engine_ranks_all_plays_at_0_and_1_ply(tmp_path):
    from robotgammon.core import Position, legal_plays
    from robotgammon.core.sampling import random_positions
    from robotgammon.td.agent import NetEngine
    from robotgammon.td.net import ProbNet, load_checkpoint, save_checkpoint

    net = ProbNet((32,))
    save_checkpoint(tmp_path / "m.pt", net, name="tiny")
    net2, meta = load_checkpoint(tmp_path / "m.pt")
    assert meta["name"] == "tiny"
    for plies in (0, 1):
        eng = NetEngine(net2, plies=plies, top_k=4)
        for pos in random_positions(5, seed=3) + [Position.initial()]:
            ranked = eng.rank_plays(pos, (4, 4))
            assert {m.play.result for m in ranked} == {p.result for p in legal_plays(pos, 4, 4)}
        assert 0 <= eng.evaluate(Position.initial()).win <= 1


def _gpu():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return None


def test_net_engine_on_a_gpu_matches_the_cpu():
    # The exact training run died at its first evaluation because the engine built
    # index tensors on the CPU while the net sat on the GPU. Games that end on the
    # move and 1-ply replies that end the game go down separate branches, so I hit both.
    device = _gpu()
    if device is None:
        pytest.skip("no GPU here")
    import copy

    import torch

    from robotgammon.core import Position
    from robotgammon.core.sampling import random_positions
    from robotgammon.td.agent import NetEngine
    from robotgammon.td.net import ProbNet

    torch.manual_seed(0)
    net = ProbNet((32,))
    me = [0] * 25
    me[0] = me[1] = 1
    opp = [0] * 25
    opp[20] = 5
    finishing = Position(tuple(me), tuple(opp))
    me = [0] * 25
    me[5] = 2
    opp = [0] * 25
    opp[0] = 1
    they_can_finish = Position(tuple(me), tuple(opp))
    for plies in (0, 1):
        cpu = NetEngine(copy.deepcopy(net), plies=plies, top_k=4)
        gpu = NetEngine(copy.deepcopy(net), plies=plies, top_k=4, device=device)
        for pos in random_positions(3, seed=5) + [Position.initial(), finishing, they_can_finish]:
            a, b = cpu.rank_plays(pos, (2, 1)), gpu.rank_plays(pos, (2, 1))
            assert [m.play.result for m in a][:3] == [m.play.result for m in b][:3]
            assert a[0].equity == pytest.approx(b[0].equity, abs=1e-4)


def test_epsilon_is_the_share_of_random_decisions(monkeypatch):
    import robotgammon.td.trainer as trainer_mod
    from robotgammon.td.trainer import TrainConfig, Trainer

    def off_greedy_share(eps: float) -> float:
        tr = Trainer(TrainConfig(hidden=(16,), games_per_round=32, epsilon=eps, epsilon_end=eps, max_turns=40))
        clean, counts = [], [0, 0]
        real_equity, real_argmax = trainer_mod.equity, tr._group_argmax

        def spy_equity(p):
            e = real_equity(p)
            clean.append(e.cpu().numpy())
            return e

        def spy_argmax(group, eq, n):
            chosen = real_argmax(group, eq, n)
            if len(clean[-1]) == len(eq):  # a move choice, not an exact backup
                greedy = real_argmax(group, clean[-1], n)
                many = np.bincount(group, minlength=n) > 1
                counts[0] += int(np.sum(chosen[many] != greedy[many]))
                counts[1] += int(np.sum(many))
            return chosen

        monkeypatch.setattr(trainer_mod, "equity", spy_equity)
        monkeypatch.setattr(tr, "_group_argmax", spy_argmax)
        tr.play_round()
        return counts[0] / max(1, counts[1])

    assert off_greedy_share(0.0) == 0.0
    assert off_greedy_share(0.05) < 0.08  # about 5%, less the times the random pick is the best one
    assert off_greedy_share(1.0) > 0.5


@needs_gnubg
def test_distillation_moves_the_net_towards_gnubg(tmp_path):
    from robotgammon.td.distill import distill
    from robotgammon.td.trainer import TrainConfig, Trainer

    tr = Trainer(TrainConfig(hidden=(32,), games_per_round=32, lr=3e-3, batch_size=256, seed=2))
    log = []
    cache = tmp_path / "labels.npz"
    distill(tr, n_positions=3000, plies=0, epochs=4, log_fn=log.append, cache=cache)
    gaps = [e["held_out_gap"] for e in log]
    # An untrained net is far from gnubg; a few epochs on gnubg's numbers bring it closer
    # on positions it never trained on.
    assert gaps[-1] < 0.7 * gaps[0]
    # The labels are kept, and a second run uses them instead of asking gnubg again.
    assert cache.exists()
    log2 = []
    distill(Trainer(TrainConfig(hidden=(32,), seed=3)), n_positions=3000, epochs=1, log_fn=log2.append, cache=cache)
    assert log2[0] == {"distill_labels": str(cache), "positions": 3000}
