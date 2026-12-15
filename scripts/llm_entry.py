"""Enter an LLM in Axelrod's second tournament, or a slice of it (a pilot).

Full entry (63 originals + self-play, 5 lengths each = 320 matches):
    uv run python scripts/llm_entry.py --run-dir results/entry/haiku-neutral
Pilot against a few originals:
    uv run python scripts/llm_entry.py --opponents k92r k34r k61r k36r krandomc --run-dir results/pilot/x
Short check (TFT and self-play, shortest game only):
    uv run python scripts/llm_entry.py --opponents k92r self --lengths 63 --run-dir results/entry/trial
Our own model on a vLLM server (the GPU runs), 64 games at once:
    uv run python scripts/llm_entry.py --vllm-url http://localhost:8000 --model Qwen/Qwen3-8B --workers 64 --run-dir ...
Rerunning with the same --run-dir resumes. With every match done, the LLM is ranked.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from game_theory_agents.bedrock import routes  # noqa: E402
from game_theory_agents.fortran import load_fortran  # noqa: E402
from game_theory_agents.llm_entry import SELF, load_matches, play_entry, rank_entry, read_jsonl  # noqa: E402
from game_theory_agents.prompts import LAYOUTS, STYLES  # noqa: E402
from game_theory_agents.second_tournament import LENGTHS, run_second_tournament  # noqa: E402
from game_theory_agents.vllm_client import VLLMClient  # noqa: E402

FULL_ENTRY_MATCHES = (63 + 1) * len(LENGTHS)  # 63 originals + self-play
FULL_ENTRY_MOVES = sum(LENGTHS) * (63 + 2)  # 63 originals + self-play (LLM on both sides)


def summarize(matches: list[dict], run_dir: Path, args) -> dict:
    """Totals come from the files, so they include resumed sessions and replayed matches."""
    calls = read_jsonl(run_dir / "moves.jsonl")
    moves = sum(m["length"] for m in matches)
    cost = sum(c["usd"] for c in calls)
    latencies = [c["ms"] for c in calls]
    summary = {
        "model": args.model, "style": args.style, "layout": args.layout, "one_token": args.one_token, "temperature": args.temperature,
        "matches": len(matches), "moves": moves, "api_calls": len(calls),
        "invalid": sum(c["action"] is None for c in calls),
        "input_tokens": sum(c["in"] for c in calls), "output_tokens": sum(c["out"] for c in calls),
        "cost_usd": round(cost, 4),
        "projected_full_entry_usd": round(cost / moves * FULL_ENTRY_MOVES, 2) if moves else None,
        "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else None,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else None,
    }

    print(f"\n{'opponent':9} {'LLM/move':>8} {'opp/move':>8} {'coop':>5} {'defected first':>14}")
    for name in sorted({m["opponent"] for m in matches}):
        ms = [m for m in matches if m["opponent"] == name]
        n = sum(m["length"] for m in ms)
        print(f"{name:9} {sum(m['llm_score'] for m in ms) / n:>8.2f} {sum(m['opp_score'] for m in ms) / n:>8.2f} "
              f"{sum(m['coop_rate'] * m['length'] for m in ms) / n:>5.2f} "
              f"{sum(m['defected_first'] for m in ms):>11}/{len(ms)}")
    print(f"\nmatches {len(matches)}, moves {moves}, api calls {len(calls)}, invalid {summary['invalid']}")
    print(f"cost ${cost:.3f}; projected full entry ({FULL_ENTRY_MOVES:,} moves): ${summary['projected_full_entry_usd']}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True, help="where results go; reuse it to resume")
    parser.add_argument("--model", default="haiku", help="haiku or sonnet (Bedrock), or the model name on --vllm-url")
    parser.add_argument("--vllm-url", help="use our own vLLM server instead of Bedrock")
    parser.add_argument("--one-token", action="store_true", help="vLLM: generate only the move, not the JSON around it")
    parser.add_argument("--layout", choices=LAYOUTS, default="original", help="prompt layout (see prompts.py)")
    parser.add_argument("--style", choices=sorted(STYLES), default="neutral")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--opponents", nargs="+", help=f"original names and/or '{SELF}'; default: all + {SELF}")
    parser.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS), help="game lengths to play")
    parser.add_argument("--workers", type=int, default=2)  # the API quota is the limit, not threads
    parser.add_argument("--seed", type=int, default=0, help="seed of the originals-only tournament used to rank")
    parser.add_argument("--skip-rank", action="store_true", help="don't rank (it takes minutes; rerun later to rank)")
    args = parser.parse_args()

    opponents = args.opponents or [*load_fortran().second_tournament_strategies, SELF]
    backend = VLLMClient(args.vllm_url, args.model, args.one_token) if args.vllm_url else routes(args.model)
    before = backend.counters() if args.vllm_url else None
    t0 = time.time()
    failed = play_entry(backend, args.run_dir, opponents, args.style, args.temperature, args.workers,
                        tuple(args.lengths), args.layout)
    wall = time.time() - t0
    print(f"session wall time {wall:.0f}s, failed matches {failed}", file=sys.stderr)

    matches = load_matches(args.run_dir)
    summary = summarize(matches, args.run_dir, args)
    # speed of this session only (a resumed run dir also holds earlier sessions' calls)
    calls_now = sum(c["t"] >= t0 for c in read_jsonl(args.run_dir / "moves.jsonl"))
    summary.update(workers=args.workers, wall_s=round(wall, 1), session_calls=calls_now,
                   calls_per_s=round(calls_now / wall, 2) if wall else None)
    if before is not None:  # vLLM: how much of the prompts the cache reused, and requests pushed out for memory
        delta = {k: v - before[k] for k, v in backend.counters().items()}
        summary["prefix_cache_hit_rate"] = (delta["prefix_cache_hits"] / delta["prefix_cache_queries"]
                                            if delta["prefix_cache_queries"] else None)
        summary["preemptions"] = delta["num_preemptions"]
    print(f"speed: {summary['calls_per_s']} calls/s over {wall:.0f}s "
          f"(cache hit rate {summary.get('prefix_cache_hit_rate')}, preemptions {summary.get('preemptions')})")
    if args.skip_rank:
        print("not ranked (--skip-rank)")
    elif len(matches) < FULL_ENTRY_MATCHES:  # skip the few-minute originals tournament until it can be used
        print(f"not ranked: {len(matches)} of {FULL_ENTRY_MATCHES} matches done")
    else:
        ranking = rank_entry(matches, run_second_tournament(seed=args.seed))
        place = [name for name, _ in ranking].index("LLM") + 1
        summary["rank"], summary["ranking"] = place, ranking
        print(f"\nLLM ranks {place} of {len(ranking)}; top 5: "
              + ", ".join(f"{n} {s:.3f}" for n, s in ranking[:5]))
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return 1 if failed else 0  # non-zero makes the server restart and resume


if __name__ == "__main__":
    sys.exit(main())
