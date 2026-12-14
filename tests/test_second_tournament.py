"""Original Fortran strategies from Axelrod's second tournament."""

import axelrod as axl
import pytest

from game_theory_agents.fortran import load_fortran, original_players
from game_theory_agents.second_tournament import LENGTHS, run_second_tournament


def test_fortran_match_matches_wrapper_docs():
    axlf = load_fortran()
    match = axl.Match((axlf.Player("k31r"), axlf.Player("k33r")), turns=5)
    C, D = axl.Action.C, axl.Action.D
    assert match.play() == [(C, C), (C, C), (C, D), (C, D), (C, C)]


def test_entrants_and_rules():
    names = [str(p) for p in original_players()]
    assert len(names) == 63 and "k92r" in names and "krandomc" in names
    assert LENGTHS == (63, 77, 151, 156, 308) and sum(LENGTHS) / 5 == 151


@pytest.mark.slow
def test_tit_for_tat_wins():
    r = run_second_tournament(seed=0)
    assert r.ranked_names[0] == "k92r"
    assert r.pair_by_length.shape == (5, 63, 63)
