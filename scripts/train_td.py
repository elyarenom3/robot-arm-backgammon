"""Train my own backgammon net by self-play.

    # fast start: sampled backups
    python scripts/train_td.py --rounds 2000 --games 512 --out runs/td/sampled
    # then refine with exact backups (21-roll expectation), warm-started
    python scripts/train_td.py --backup exact --resume runs/td/sampled/last.pt \\
        --lr 1.5e-4 --end-lr 1.5e-5 --rounds 500 --out runs/td/exact
    # optional: gnubg relabelling on top
    python scripts/train_td.py --resume runs/td/exact/best.pt --distill 200000 --rounds 0 \\
        --lr 1e-4 --out runs/td/distilled    # writes distilled.pt

Every --eval-every rounds the net plays a paired-dice duel against the heuristic engine
(and gnubg 0-ply with --eval-gnubg) and the best checkpoint is kept.
"""

from __future__ import annotations

import argparse
import copy

from robotgammon.engine.simple import HeuristicEngine
from robotgammon.eval.duel import duel
from robotgammon.td.agent import NetEngine
from robotgammon.td.net import load_checkpoint, save_checkpoint
from robotgammon.td.trainer import TrainConfig, Trainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="512,512,256,256")
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--backup", choices=["sampled", "exact"], default="sampled")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--end-lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--start-round", type=int, default=0, help="carry on a run that stopped after this many rounds")
    ap.add_argument("--out", default="runs/td/run")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--eval-gnubg", action="store_true")
    ap.add_argument("--distill", type=int, default=0, help="relabel this many positions with gnubg 2-ply")
    ap.add_argument("--distill-epochs", type=int, default=3)
    ap.add_argument("--labels", default=None, help="where to keep gnubg's labels (.npz), reused if it exists")
    args = ap.parse_args()

    cfg = TrainConfig(
        hidden=tuple(int(x) for x in args.hidden.split(",")),
        rounds=args.rounds,
        games_per_round=args.games,
        backup=args.backup,
        lr=args.lr,
        end_lr=args.end_lr,
        batch_size=args.batch,
        epsilon=args.epsilon,
        device=args.device,
        seed=args.seed,
        out_dir=args.out,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
    )
    net = None
    if args.resume:
        net, _ = load_checkpoint(args.resume, args.device)
        cfg.hidden = net.hidden
    trainer = Trainer(cfg, net)
    trainer.round = args.start_round

    def evaluate(tr: Trainer) -> dict:
        # On the CPU: one position at a time, the GPU only gets in the way.
        me = NetEngine(copy.deepcopy(tr.net).cpu(), plies=0, device="cpu")
        res = duel(me, HeuristicEngine(), games=args.eval_games, seed=tr.round, use_cube=False)
        out = {"vs_heuristic_ppg": res.ppg, "score": res.ppg}
        if args.eval_gnubg:
            from robotgammon.engine.gnubg_engine import GnubgEngine, GnubgSettings

            g0 = GnubgEngine(GnubgSettings(checker_plies=0, cube_plies=0))
            r2 = duel(me, g0, games=args.eval_games, seed=tr.round, use_cube=False)
            out["vs_gnubg0_ppg"] = r2.ppg
            out["score"] = r2.ppg
        return out

    if args.distill:
        from robotgammon.td.distill import distill

        distill(trainer, n_positions=args.distill, epochs=args.distill_epochs, cache=args.labels)
        # trainer.run only saves inside its loop, so with --rounds 0 (the usual way to
        # distill) nothing would be kept. I save the fine-tuned net here.
        trainer.out.mkdir(parents=True, exist_ok=True)
        save_checkpoint(trainer.out / "distilled.pt", trainer.net, distilled=args.distill)
    trainer.run(evaluate=evaluate)


if __name__ == "__main__":
    main()
