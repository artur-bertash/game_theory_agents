"""Run the Axelrod tournament 1 replica over many seeds and save rank distributions.

Usage: uv run python scripts/first_tournament.py --seeds 100
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from game_theory_agents.first_tournament import (  # noqa: E402
    REPORTED_1980_RANKING,
    run_first_tournament,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results/first_tournament"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    names = REPORTED_1980_RANKING
    ranks = {n: [] for n in names}
    scores = {n: [] for n in names}
    coop = {n: [] for n in names}
    for seed in range(args.seeds):
        r = run_first_tournament(seed=seed)
        for pos, n in enumerate(r.ranked_names, start=1):
            ranks[n].append(pos)
        for i, n in enumerate(r.names):
            scores[n].append(float(r.mean_score[i]))
            coop[n].append(float(r.cooperation_rate[i]))
        print(f"seed {seed}: winner {r.ranked_names[0]}", file=sys.stderr)

    rows = []
    for orig_rank, n in enumerate(names, start=1):
        rk = np.array(ranks[n])
        sc = np.array(scores[n])
        lo, hi = np.percentile(sc, [2.5, 97.5])
        rows.append({
            "strategy": n,
            "rank_1980": orig_rank,
            "mean_rank": float(rk.mean()),
            "win_rate": float((rk == 1).mean()),
            "top3_rate": float((rk <= 3).mean()),
            "mean_score": float(sc.mean()),
            "score_2.5pct": float(lo),
            "score_97.5pct": float(hi),
            "cooperation_rate": float(np.mean(coop[n])),
        })
    rows.sort(key=lambda row: row["mean_rank"])

    (args.out / "summary.json").write_text(json.dumps({"seeds": args.seeds, "rows": rows}, indent=2))
    print(f"{'strategy':45} {'1980':>4} {'mean rank':>9} {'wins':>6} {'top3':>6} {'score':>7} {'95% range':>15} {'coop':>5}")
    for row in rows:
        print(
            f"{row['strategy']:45} {row['rank_1980']:>4} {row['mean_rank']:>9.2f} "
            f"{row['win_rate']:>6.0%} {row['top3_rate']:>6.0%} {row['mean_score']:>7.1f} "
            f"{row['score_2.5pct']:>7.1f}-{row['score_97.5pct']:<7.1f} {row['cooperation_rate']:>5.0%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
