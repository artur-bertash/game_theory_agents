"""Check the replica matches the axelrod library's documented runs and Axelrod's rules."""

import pytest

from game_theory_agents.first_tournament import REPORTED_1980_RANKING, run_first_tournament

# Rankings published in the axelrod docs ("Running Axelrod's First Tournament").
DOCUMENTED = {
    1: [
        "First by Stein and Rapoport: 0.05: (D, D)", "First by Grofman", "First by Shubik",
        "Tit For Tat", "First by Nydegger", "First by Tideman and Chieruzzi: (D, D)", "Grudger",
        "First by Davis: 10", "First by Graaskamp: 0.05", "First by Downing",
        "First by Feld: 1.0, 0.5, 200", "First by Tullock", "First by Joss: 0.9",
        "First by Anonymous", "Random: 0.5",
    ],
    136: [
        "First by Grofman", "First by Stein and Rapoport: 0.05: (D, D)", "Tit For Tat",
        "First by Shubik", "First by Tideman and Chieruzzi: (D, D)", "First by Nydegger",
        "Grudger", "First by Davis: 10", "First by Downing", "First by Graaskamp: 0.05",
        "First by Feld: 1.0, 0.5, 200", "First by Joss: 0.9", "First by Tullock",
        "Random: 0.5", "First by Anonymous",
    ],
    1408: [
        "Tit For Tat", "First by Stein and Rapoport: 0.05: (D, D)", "First by Grofman",
        "First by Shubik", "First by Tideman and Chieruzzi: (D, D)", "First by Nydegger",
        "Grudger", "First by Davis: 10", "First by Graaskamp: 0.05", "First by Downing",
        "First by Feld: 1.0, 0.5, 200", "First by Tullock", "First by Joss: 0.9",
        "First by Anonymous", "Random: 0.5",
    ],
}


@pytest.mark.parametrize("seed", sorted(DOCUMENTED))
def test_matches_documented_ranking(seed):
    assert run_first_tournament(seed=seed).library_ranked_names == DOCUMENTED[seed]


def test_rules_match_axelrod_1980():
    r = run_first_tournament(seed=1)
    assert len(r.names) == 15 == len(REPORTED_1980_RANKING)
    assert REPORTED_1980_RANKING[0] == "Tit For Tat"
    # self-play included, 200 turns: TFT vs itself cooperates every turn -> 3 per turn
    assert r.raw.payoff_matrix[0][0] == 3.0
    assert r.raw.match_lengths[0][0][0] == 200
    assert r.raw.repetitions == 5


def test_same_seed_is_reproducible():
    assert run_first_tournament(seed=7).ranked_names == run_first_tournament(seed=7).ranked_names
