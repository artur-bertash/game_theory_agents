"""Run Axelrod's second tournament (original Fortran strategies) over many seeds.

Usage: uv run python scripts/second_tournament.py --seeds 30
Compares against the revival paper (Glynatsi, Knight et al. 2025): TFT (k92r)
ranks 1st with 2.878 per move and wins 63.3% of 25,000 runs.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from game_theory_agents.fortran import original_rank  # noqa: E402
from game_theory_agents.second_tournament import run_second_tournament  # noqa: E402

PAPER_TOP15 = {
    "k92r": 2.878, "k42r": 2.861, "k49r": 2.826, "k44r": 2.826, "k75r": 2.826,
    "k32r": 2.817, "k84r": 2.812, "k41r": 2.811, "k60r": 2.810, "k68r": 2.808,
    "k35r": 2.801, "k61r": 2.791, "k72r": 2.776, "k46r": 2.772, "k83r": 2.743,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("results/second_tournament"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    scores, ranks, names = [], [], None
    for seed in range(args.seeds):
        r = run_second_tournament(seed=seed)
        names = r.names
        scores.append(r.score_per_move)
        ranks.append([r.ranked_names.index(n) + 1 for n in names])
        print(f"seed {seed}: winner {r.ranked_names[0]}", file=sys.stderr, flush=True)

    scores, ranks = np.array(scores), np.array(ranks)
    rows = []
    for i, n in enumerate(names):
        rows.append({
            "strategy": n,
            "original_rank": original_rank(n),
            "mean_score": float(scores[:, i].mean()),
            "paper_score": PAPER_TOP15.get(n),
            "mean_rank": float(ranks[:, i].mean()),
            "win_rate": float((ranks[:, i] == 1).mean()),
        })
    rows.sort(key=lambda row: row["mean_rank"])
    (args.out / "summary.json").write_text(json.dumps({"seeds": args.seeds, "rows": rows}, indent=2))

    print(f"{'strategy':10} {'1980':>4} {'mean rank':>9} {'wins':>6} {'score':>6} {'paper':>6}")
    for row in rows[:20]:
        paper = f"{row['paper_score']:.3f}" if row["paper_score"] else ""
        print(f"{row['strategy']:10} {row['original_rank']:>4} {row['mean_rank']:>9.2f} "
              f"{row['win_rate']:>6.0%} {row['mean_score']:>6.3f} {paper:>6}")
    print("...")
    for row in rows[-3:]:
        print(f"{row['strategy']:10} {row['original_rank']:>4} {row['mean_rank']:>9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
