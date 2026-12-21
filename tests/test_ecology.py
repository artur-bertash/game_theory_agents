"""Evolution on the payoff table: checked against brute force and known special cases."""

import numpy as np
import pytest

from game_theory_agents.ecology import ecological, fixation
from game_theory_agents.llm_entry import LLM, SELF, table_with_llm
from game_theory_agents.second_tournament import SecondTournamentResult


def _moran_brute_force(a, b, c, d, n):
    """Fixation probability by solving the Moran Markov chain directly."""
    m = np.zeros((n + 1, n + 1))
    m[0, 0] = m[n, n] = 1
    for k in range(1, n):
        f = (a * (k - 1) + b * (n - k)) / (n - 1)
        g = (c * k + d * (n - k - 1)) / (n - 1)
        up = k * f / (k * f + (n - k) * g) * (n - k) / n  # a mutant is born, a resident dies
        down = (n - k) * g / (k * f + (n - k) * g) * k / n
        m[k, k + 1], m[k, k - 1], m[k, k] = up, down, 1 - up - down
    # absorption probabilities: solve (I - Q) h = R over the transient states
    q = m[1:n, 1:n]
    r = m[1:n, n]
    h = np.linalg.solve(np.eye(n - 1) - q, r)
    return h[0]


def test_neutral_drift_fixes_with_probability_one_over_n():
    v = np.full((2, 2), 2.5)
    assert fixation(v, 0, 1, n=50) == pytest.approx(1 / 50)


@pytest.mark.parametrize("payoffs", [(3, 0, 5, 1), (3, 1, 1, 3), (1, 5, 0, 3), (2.9, 2.2, 2.4, 2.6)])
def test_fixation_matches_the_markov_chain(payoffs):
    a, b, c, d = payoffs
    v = np.array([[a, b], [c, d]], dtype=float)
    assert fixation(v, 0, 1, n=20) == pytest.approx(_moran_brute_force(a, b, c, d, 20), rel=1e-9)


def test_ecological_follows_the_replicator_rule():
    v = np.array([[3.0, 0.0], [5.0, 1.0]])  # cooperator vs defector: defectors take over
    shares = ecological(v, generations=50)
    p = np.array([0.5, 0.5])
    fit = v @ p
    assert shares[1] == pytest.approx(p * fit / (p @ fit))
    assert shares[-1][1] > 0.999 and np.allclose(shares.sum(axis=1), 1)


def test_llm_becomes_one_more_row_and_column():
    originals = SecondTournamentResult(names=["a", "b"], score_per_move=np.zeros(2),
                                       pair_score_per_move=np.array([[3.0, 2.0], [2.5, 1.0]]), ranked_names=[])
    matches = [{"opponent": "a", "length": 10, "llm_score": 30, "opp_score": 30},
               {"opponent": "b", "length": 10, "llm_score": 0, "opp_score": 50},
               {"opponent": SELF, "length": 10, "llm_score": 20, "opp_score": 40}]
    names, v = table_with_llm(matches, originals)
    assert names[-1] == LLM
    assert v.tolist() == [[3.0, 2.0, 3.0], [2.5, 1.0, 5.0], [3.0, 0.0, 3.0]]
    with pytest.raises(ValueError):
        table_with_llm(matches[:2], originals)
