"""My own backgammon net: PureTD-style self-play TD(0) with exact Bellman backups.

Modules:
    fastmoves  numba afterstate generator (checked against robotgammon.core.moves)
    encoding   Tesauro's 196 inputs
    net        five-output MLP with consistent cumulative probabilities
    trainer    batched self-play, sampled or exact backups, Adam
    agent      the net as an Engine (0-ply or 1-ply expectiminimax)
    distill    relabel positions with gnubg and fine-tune
"""
