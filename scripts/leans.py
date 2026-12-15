"""Same-situation comparison of models (see src/game_theory_agents/leans.py).

Measure P(cooperate) in every situation of a finished run, on the model a vLLM server is serving:
    uv run python scripts/leans.py measure --from results/gpu/fp16-r1 --vllm-url http://localhost:8000 \
        --model Qwen/Qwen3-8B-AWQ --out results/gpu/leans/int4.jsonl
Compare two measurements (same model twice = noise floor):
    uv run python scripts/leans.py compare results/gpu/leans/fp16.jsonl results/gpu/leans/int4.jsonl
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from game_theory_agents.leans import compare, measure, situations  # noqa: E402
from game_theory_agents.llm_entry import load_matches, read_jsonl  # noqa: E402
from game_theory_agents.prompts import LAYOUTS, STYLES  # noqa: E402
from game_theory_agents.vllm_client import VLLMClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--from", dest="run_dir", type=Path, required=True, help="finished run whose situations to use")
    m.add_argument("--vllm-url", required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--style", choices=sorted(STYLES), default="neutral")
    m.add_argument("--layout", choices=LAYOUTS, default="original")
    m.add_argument("--workers", type=int, default=64)
    c = sub.add_parser("compare")
    c.add_argument("base", type=Path)
    c.add_argument("other", type=Path)
    args = parser.parse_args()

    if args.command == "measure":
        todo = situations(load_matches(args.run_dir))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print(f"{len(todo)} distinct situations -> {args.out}", file=sys.stderr)
        failed = measure(VLLMClient(args.vllm_url, args.model), todo, args.out, args.style, args.layout, args.workers)
        print(f"failed {failed} (rerun to retry)", file=sys.stderr)
        return 1 if failed else 0
    print(json.dumps(compare(read_jsonl(args.base), read_jsonl(args.other)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
