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

import axelrod as axl
import numpy as np

from game_theory_agents.fortran import original_players

LENGTHS = (63, 77, 151, 156, 308)


@dataclass
class SecondTournamentResult:
    names: list[str]
    score_per_move: np.ndarray  # per player, averaged over all moves in all games
    pair_score_per_move: np.ndarray  # [i, j]: i's mean payoff per move against j
    pair_by_length: np.ndarray  # [k, i, j]: i's mean payoff per move against j in game k
    ranked_names: list[str]


def run_second_tournament(
    seed: int,
    extra_players: list[axl.Player] | None = None,
    lengths: tuple[int, ...] = LENGTHS,
) -> SecondTournamentResult:
    players = original_players() + list(extra_players or [])
    by_length = []
    for k, length in enumerate(lengths):
        tournament = axl.Tournament(players=players, turns=length, repetitions=1, seed=seed * 1000 + k)
        res = tournament.play(progress_bar=False)  # serial: any `processes` value starts workers that can hang
        by_length.append(np.array(res.payoff_matrix))
    names = [str(p) for p in res.players]

    by_length = np.stack(by_length)
    weights = np.array(lengths)[:, None, None] / sum(lengths)
    pair = (by_length * weights).sum(axis=0)
    score = pair.mean(axis=1)
    order = np.argsort(-score, kind="stable")
    return SecondTournamentResult(
        names=names,
        score_per_move=score,
        pair_score_per_move=pair,
        pair_by_length=by_length,
        ranked_names=[names[i] for i in order],
    )
