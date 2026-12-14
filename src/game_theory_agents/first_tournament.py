"""Replica of Axelrod's first tournament (1980) using the axelrod library.

Rules matched to the original: the 14 submitted strategies plus Random,
round-robin including self-play, 200 known turns, 5 repetitions,
payoffs R=3 (CC), P=1 (DD), T=5 / S=0 (DC).

Not matchable: the original source code is lost, so the strategies are
reimplementations from Axelrod's text descriptions (see each strategy's
docstring), and the original random draws are gone.
"""

from dataclasses import dataclass

import axelrod as axl
import numpy as np

TURNS = 200
REPETITIONS = 5

# Ranking Axelrod reported in 1980 (axl.axelrod_first_strategies is in this order).
REPORTED_1980_RANKING = [str(s()) for s in axl.axelrod_first_strategies]


def first_tournament_players(extra_players: list[axl.Player] | None = None) -> list[axl.Player]:
    """Fresh instances of the original entrants, plus any extra players (e.g. LLMs)."""
    return [s() for s in axl.axelrod_first_strategies] + list(extra_players or [])


@dataclass
class FirstTournamentResult:
    names: list[str]
    mean_score: np.ndarray  # per player: mean score per 200-turn match, over repetitions
    ranked_names: list[str]  # ranked by mean_score, as Axelrod did
    library_ranked_names: list[str]  # axelrod library's own ranking (median normalised score)
    cooperation_rate: np.ndarray  # per player: fraction of moves that were C
    raw: axl.ResultSet


def run_first_tournament(
    seed: int,
    extra_players: list[axl.Player] | None = None,
    turns: int = TURNS,
    repetitions: int = REPETITIONS,
) -> FirstTournamentResult:
    players = first_tournament_players(extra_players)
    tournament = axl.Tournament(players=players, turns=turns, repetitions=repetitions, seed=seed)
    results = tournament.play(progress_bar=False)

    # normalised_scores[i][r] = player i's mean score per turn in repetition r
    per_turn = np.array(results.normalised_scores)
    mean_score = per_turn.mean(axis=1) * turns
    order = np.argsort(-mean_score, kind="stable")
    names = [str(p) for p in results.players]

    total_moves = turns * len(players) * repetitions
    coop = np.array([sum(row) for row in results.cooperation]) / total_moves

    return FirstTournamentResult(
        names=names,
        mean_score=mean_score,
        ranked_names=[names[i] for i in order],
        library_ranked_names=list(results.ranked_names),
        cooperation_rate=coop,
        raw=results,
    )
