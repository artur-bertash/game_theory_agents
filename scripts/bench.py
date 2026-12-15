"""One step of the speed ladder: play a fixed slice of the tournament on a vLLM server and time it.

The slice is every original plus self-play at the shortest length (64 games,
~4,100 moves), enough to keep 64 games in flight. Server settings (prefix
caching on/off, quantization) are set when starting `vllm serve`; --label says
which step this is. Appends one row to --out.
    uv run python scripts/bench.py --label batched --workers 64 --vllm-url http://localhost:8000 --model Qwen/Qwen3-8B
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from game_theory_agents.fortran import load_fortran  # noqa: E402
from game_theory_agents.llm_entry import SELF, play_entry, read_jsonl  # noqa: E402
from game_theory_agents.prompts import LAYOUTS  # noqa: E402
from game_theory_agents.vllm_client import VLLMClient  # noqa: E402


def cache_hit_rate(before: dict, after: dict) -> float | None:
    """Share of prompt tokens served from the prefix cache during the run."""
    def delta(word):
        keys = [k for k in after if word in k]
        return sum(after[k] - before.get(k, 0.0) for k in keys) if keys else None
    hits, queries = delta("prefix_cache_hits"), delta("prefix_cache_queries")
    return hits / queries if hits is not None and queries else None


def gpu_memory_mib() -> int | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    return int(out.stdout.split()[0]) if out.returncode == 0 else None


def stats(run_dir: Path, wall_s: float) -> dict:
    calls = read_jsonl(run_dir / "moves.jsonl")
    ms = [c["ms"] for c in calls]
    return {
        "calls": len(calls),
        "wall_s": round(wall_s, 1),
        "calls_per_s": round(len(calls) / wall_s, 2) if wall_s else None,
        "latency_ms_p50": float(np.percentile(ms, 50)) if ms else None,
        "latency_ms_p99": float(np.percentile(ms, 99)) if ms else None,
        "prompt_tokens": sum(c["in"] for c in calls),
        "invalid": sum(c["action"] is None for c in calls),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="ladder step, e.g. baseline, batched, prefix-cache, append")
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--layout", choices=LAYOUTS, default="original")
    parser.add_argument("--length", type=int, default=63)
    parser.add_argument("--opponents", nargs="+", help="default: all originals + self")
    parser.add_argument("--limit", type=int, help="only the first N originals (+ self)")
    parser.add_argument("--run-dir", type=Path, help="where the games go (default: a new dir next to --out)")
    parser.add_argument("--out", type=Path, default=Path("results/gpu/bench.jsonl"))
    args = parser.parse_args()

    client = VLLMClient(args.vllm_url, args.model)
    opponents = args.opponents or [*load_fortran().second_tournament_strategies[:args.limit], SELF]
    run_dir = args.run_dir or args.out.parent / "bench" / f"{args.label}-{int(time.time())}"
    before = client.metrics()
    t0 = time.perf_counter()
    failed = play_entry(client, run_dir, opponents, workers=args.workers, lengths=(args.length,), layout=args.layout)
    row = {"label": args.label, "model": args.model, "workers": args.workers, "layout": args.layout,
           "games": len(opponents), "length": args.length, "run_dir": str(run_dir), "failed": failed,
           **stats(run_dir, time.perf_counter() - t0),
           "prefix_cache_hit_rate": cache_hit_rate(before, client.metrics()), "gpu_memory_mib": gpu_memory_mib()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
