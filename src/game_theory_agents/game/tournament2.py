"""Axelrod's second tournament (1980), run with the ORIGINAL Fortran strategies.

The 63 entries (62 submissions + RANDOM) are the original Fortran functions from
Axelrod's published source (Axelrod-Python/TourExec), called through the
axelrod_fortran wrapper. Rules follow Axelrod (1980b) as reconstructed by
Glynatsi, Knight et al. ("Reviving, reproducing, and revisiting Axelrod's second
tournament", 2025): every pair, including each strategy against a copy of
itself, plays five games of lengths 63, 77, 151, 156 and 308; payoffs
R=3, P=1, T=5, S=0; ranking by average payoff per move.

The Fortran functions never see the game length. LLM players must not either.

Setup: compile TourExec (`make` in vendor/TourExec, needs gfortran) or set
TOUREXEC_LIB to the path of libstrategies.so. Call `load_fortran()` from the
main process before building players (it is safe to call more than once).
"""

import ctypes.util
import multiprocessing
import os
from dataclasses import dataclass
from pathlib import Path

import axelrod as axl
import numpy as np

LENGTHS = (63, 77, 151, 156, 308)
DEFAULT_LIB = Path(__file__).resolve().parents[3] / "vendor/TourExec/bin/libstrategies.so"

_axlf = None


def load_fortran():
    """Import axelrod_fortran, working around two macOS issues.

    1. `import axelrod` forces the 'spawn' start method; axelrod_fortran starts a
       multiprocessing manager at import time, which under 'spawn' re-imports
       itself in a loop. We switch to 'fork' before importing it.
    2. On macOS ctypes.util.find_library looks for .dylib, not .so, so we point
       it at the compiled library explicitly.
    """
    global _axlf
    if _axlf is not None:
        return _axlf
    lib = Path(os.environ.get("TOUREXEC_LIB", DEFAULT_LIB))
    if not lib.exists():
        raise FileNotFoundError(f"{lib} not found: run `make` in vendor/TourExec (needs gfortran)")
    multiprocessing.set_start_method("fork", force=True)
    original_find = ctypes.util.find_library
    ctypes.util.find_library = lambda name: str(lib) if name == "strategies" else original_find(name)
    import axelrod_fortran

    _axlf = axelrod_fortran
    return _axlf


def original_players() -> list[axl.Player]:
    axlf = load_fortran()
    return [axlf.Player(name) for name in axlf.second_tournament_strategies]


def original_rank(name: str) -> int | None:
    return load_fortran().characteristics.get(name, {}).get("original_rank")


@dataclass
class Tournament2Result:
    names: list[str]
    score_per_move: np.ndarray  # per player, averaged over all moves in all games
    pair_score_per_move: np.ndarray  # [i, j]: i's mean payoff per move against j
    pair_by_length: np.ndarray  # [k, i, j]: i's mean payoff per move against j in game k
    ranked_names: list[str]


def run_tournament2(
    seed: int,
    extra_players: list[axl.Player] | None = None,
    lengths: tuple[int, ...] = LENGTHS,
) -> Tournament2Result:
    players = original_players() + list(extra_players or [])
    by_length = []
    for k, length in enumerate(lengths):
        tournament = axl.Tournament(players=players, turns=length, repetitions=1, seed=seed * 1000 + k)
        res = tournament.play(progress_bar=False, processes=1)
        by_length.append(np.array(res.payoff_matrix))
    names = [str(p) for p in res.players]

    by_length = np.stack(by_length)
    weights = np.array(lengths)[:, None, None] / sum(lengths)
    pair = (by_length * weights).sum(axis=0)
    score = pair.mean(axis=1)
    order = np.argsort(-score, kind="stable")
    return Tournament2Result(
        names=names,
        score_per_move=score,
        pair_score_per_move=pair,
        pair_by_length=by_length,
        ranked_names=[names[i] for i in order],
    )
