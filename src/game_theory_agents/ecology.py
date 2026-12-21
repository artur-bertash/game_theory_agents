"""Evolution on the tournament's payoff table: who survives when strategies reproduce by score?

Two classic models, both computed exactly from the pairwise payoffs (no new games):
- Axelrod's ecological tournament (1984): an infinite population; each generation a
  strategy's share grows in proportion to its average payoff against the current mix
  (discrete replicator dynamics).
- The Moran process (Nowak et al. 2004): a finite population of N; one individual
  reproduces (chance proportional to payoff) and a random one dies. The exact
  probability that a single mutant takes over a resident population is a closed form,
  compared against the neutral benchmark 1/N.
"""

import numpy as np


def ecological(v: np.ndarray, generations: int = 1000, start: np.ndarray | None = None) -> np.ndarray:
    """Population shares per generation, shape (generations + 1, players). Replicator dynamics:
    share_i <- share_i * fitness_i / mean fitness, fitness_i = sum_j share_j * v[i, j]."""
    p = np.full(len(v), 1 / len(v)) if start is None else start / start.sum()
    history = [p]
    for _ in range(generations):
        fitness = v @ p
        p = p * fitness / (p @ fitness)
        history.append(p)
    return np.array(history)


def fixation(v: np.ndarray, mutant: int, resident: int, n: int = 100, w: float = 1.0) -> float:
    """Exact probability that one `mutant` takes over a population of n-1 `resident`s (Moran process,
    fitness = 1 - w + w * average payoff against everyone else). Neutral drift gives 1/n."""
    a, b = v[mutant, mutant], v[mutant, resident]
    c, d = v[resident, mutant], v[resident, resident]
    k = np.arange(1, n)  # number of mutants
    f = 1 - w + w * (a * (k - 1) + b * (n - k)) / (n - 1)
    g = 1 - w + w * (c * k + d * (n - k - 1)) / (n - 1)
    # rho = 1 / (1 + sum_j prod_{k<=j} g_k / f_k), computed in log space to avoid overflow
    if (f <= 0).any():  # a mutant that earns nothing never reproduces at that count
        return 0.0
    with np.errstate(divide="ignore"):  # g = 0 gives log 0 = -inf: residents never reproduce, fine
        log_ratios = np.cumsum(np.log(g) - np.log(f))
    top = log_ratios.max(initial=0.0)
    return float(np.exp(-top) / (np.exp(-top) + np.exp(log_ratios - top).sum()))
