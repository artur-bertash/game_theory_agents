"""Axelrod's second tournament (1980), run with the ORIGINAL Fortran strategies.

The 63 entries (62 submissions + RANDOM) are the original Fortran functions from
Axelrod's published source (Axelrod-Python/TourExec), called through the
axelrod_fortran wrapper. Rules follow Axelrod (1980b) as reconstructed by
Glynatsi, Knight et al. ("Reviving, reproducing, and revisiting Axelrod's second
tournament", 2025): every pair, including each strategy against a copy of
itself, plays five games of lengths 63, 77, 151, 156 and 308; payoffs
R=3, P=1, T=5, S=0; ranking by average payoff per move.

The Fortran functions never see the game length. LLM players must not either.
"""

from dataclasses import dataclass
from pathlib import Path

import axelrod as axl
import numpy as np

from game_theory_agents.fortran import original_players

LENGTHS = (63, 77, 151, 156, 308)
CACHE = Path("results/second_tournament")


@dataclass
class SecondTournamentResult:
    names: list[str]
    score_per_move: np.ndarray  # per player, averaged over all moves in all games
    pair_score_per_move: np.ndarray  # [i, j]: i's mean payoff per move against j
    ranked_names: list[str]


def run_second_tournament(seed: int) -> SecondTournamentResult:
    players = original_players()
    by_length = []
    for k, length in enumerate(LENGTHS):
        tournament = axl.Tournament(players=players, turns=length, repetitions=1, seed=seed * 1000 + k)
        res = tournament.play(progress_bar=False)  # serial: any `processes` value starts workers that can hang
        by_length.append(np.array(res.payoff_matrix))
    names = [str(p) for p in res.players]

    by_length = np.stack(by_length)
    weights = np.array(LENGTHS)[:, None, None] / sum(LENGTHS)
    pair = (by_length * weights).sum(axis=0)
    score = pair.mean(axis=1)
    order = np.argsort(-score, kind="stable")
    return SecondTournamentResult(
        names=names,
        score_per_move=score,
        pair_score_per_move=pair,
        ranked_names=[names[i] for i in order],
    )


def cached_second_tournament(seed: int) -> SecondTournamentResult:
    """run_second_tournament (minutes), saved per seed in results/second_tournament."""
    path = CACHE / f"pairs_seed{seed}.npz"
    if path.exists():
        z = np.load(path)
        names = list(z["names"])
        return SecondTournamentResult(names, z["score"], z["pair"], [names[i] for i in np.argsort(-z["score"], kind="stable")])
    r = run_second_tournament(seed=seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, names=np.array(r.names), score=r.score_per_move, pair=r.pair_score_per_move)
    return r
