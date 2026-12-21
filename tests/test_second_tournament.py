"""Original Fortran strategies from Axelrod's second tournament."""

import axelrod as axl
import pytest

from game_theory_agents.fortran import load_fortran, original_players
from game_theory_agents.second_tournament import run_second_tournament


def test_fortran_match_matches_wrapper_docs():
    axlf = load_fortran()
    match = axl.Match((axlf.Player("k31r"), axlf.Player("k33r")), turns=5)
    C, D = axl.Action.C, axl.Action.D
    assert match.play() == [(C, C), (C, C), (C, D), (C, D), (C, C)]


def test_entrants():
    names = [str(p) for p in original_players()]
    assert len(names) == 63 and "k92r" in names and "krandomc" in names


@pytest.mark.slow
def test_tit_for_tat_wins():
    r = run_second_tournament(seed=0)
    assert r.ranked_names[0] == "k92r"


def test_strategies_receive_their_own_last_move():
    """k74r alternates after its opening defection; garbage in its own-last-move
    argument (the old arm64 ctypes bug) made it defect forever instead."""
    axlf = load_fortran()
    match = axl.Match((axlf.Player("k74r"), axlf.Player("k92r")), turns=63)
    match.play()
    assert match.final_score() == (160, 155)  # same as Axelrod's own TourExec driver
