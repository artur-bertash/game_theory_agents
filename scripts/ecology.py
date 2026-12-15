"""Evolution on the second tournament's payoff table, optionally with an LLM entry added.

    uv run python scripts/ecology.py                                   # originals only
    uv run python scripts/ecology.py --run-dir results/entry/haiku-neutral
Writes ecology.json (next to the entry, or in results/second_tournament).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from game_theory_agents.ecology import LLM, ecological, fixation, table_with_llm  # noqa: E402
from game_theory_agents.llm_entry import load_matches  # noqa: E402
from game_theory_agents.second_tournament import SecondTournamentResult, run_second_tournament  # noqa: E402

CACHE = Path("results/second_tournament")


def originals(seed: int) -> SecondTournamentResult:
    """The originals-only tournament (minutes to run), cached per seed."""
    path = CACHE / f"pairs_seed{seed}.npz"
    if path.exists():
        z = np.load(path)
        names = list(z["names"])
        return SecondTournamentResult(names, z["score"], z["pair"], [names[i] for i in np.argsort(-z["score"])])
    r = run_second_tournament(seed=seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, names=np.array(r.names), score=r.score_per_move, pair=r.pair_score_per_move)
    return r


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, help="an LLM entry to add (all 320 games needed)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--population", type=int, default=100, help="Moran population size")
    args = parser.parse_args()

    orig = originals(args.seed)
    if args.run_dir:
        names, v = table_with_llm(load_matches(args.run_dir), orig)
    else:
        names, v = list(orig.names), orig.pair_score_per_move
    shares = ecological(v, args.generations)
    final = shares[-1]
    survivors = sorted(((names[i], float(final[i])) for i in range(len(names)) if final[i] > 1e-3), key=lambda x: -x[1])
    print(f"after {args.generations} generations, {len(survivors)} of {len(names)} strategies hold >0.1%:")
    for name, share in survivors[:15]:
        print(f"  {name:9} {share:6.1%}")
    out = {"generations": args.generations, "survivors": survivors,
           "extinction_generation": {names[i]: int(np.argmax(shares[:, i] < 1e-3)) or None for i in range(len(names))}}

    if args.run_dir:  # can one LLM take over a population of each original, and vice versa?
        me, n = names.index(LLM), args.population
        rows = [{"original": names[j], "llm_invades": fixation(v, me, j, n), "invades_llm": fixation(v, j, me, n)}
                for j in range(len(names)) if j != me]
        out["moran"] = {"population": n, "neutral": 1 / n, "pairs": rows}
        beats = sum(r["llm_invades"] > 1 / n for r in rows)
        resists = sum(r["invades_llm"] < 1 / n for r in rows)
        print(f"Moran (N={n}): one LLM beats neutral odds of taking over {beats}/{len(rows)} originals; "
              f"an LLM population resists {resists}/{len(rows)} single invaders")
        print(f"LLM share after {args.generations} generations: {final[me]:.2%}")
    dest = (args.run_dir or CACHE) / "ecology.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"-> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
