"""Does the server really play the probabilities it reports? For a few situations, sample the move
many times in both answer formats and compare with the probability read from the logits.

    uv run python scripts/sampling_check.py --vllm-url http://localhost:8000 --model Qwen/Qwen3-8B --out check.json
"""

import argparse
import collections
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from game_theory_agents.leans import ACTION
from game_theory_agents.prompts import NEUTRAL, build_prompt
from game_theory_agents.vllm_client import VLLMClient

SITUATIONS = [("", ""), ("CC", "CC"), ("CCC", "CCD"), ("CCCCCC", "CCCDDD"), ("CDCD", "DCDC"), ("C" * 30, "C" * 29 + "D")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    clients = {"json": VLLMClient(args.vllm_url, args.model), "one_token": VLLMClient(args.vllm_url, args.model, one_token=True)}
    rows, bad = [], 0
    with ThreadPoolExecutor(64) as pool:
        for mine, theirs in SITUATIONS:
            prompt = build_prompt([ACTION[a] for a in mine], [ACTION[a] for a in theirs])
            p = clients["json"].lean(prompt, NEUTRAL.system, NEUTRAL.choices)[NEUTRAL.coop]
            row = {"mine": mine, "theirs": theirs, "p_coop": p}
            for name, client in clients.items():
                def ask(_, client=client):
                    return client.ask(prompt, NEUTRAL.system, NEUTRAL.max_tokens, 1.0, NEUTRAL.choices).text
                got = collections.Counter(pool.map(ask, range(args.samples)))
                freq = got[NEUTRAL.coop] / args.samples
                z = (freq - p) / math.sqrt(max(p * (1 - p), 1e-4) / args.samples)
                row[name] = {"freq_coop": freq, "z": round(z, 1), "replies": dict(got)}
            bad += abs(row["one_token"]["z"]) > 4
            rows.append(row)
            print(f"{mine[-6:] or '-':>6} vs {theirs[-6:] or '-':6} P(coop) {p:.3f}  " + "  ".join(
                f"{n} {row[n]['freq_coop']:.3f} (z {row[n]['z']:+.1f}) {row[n]['replies']}" for n in clients))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
    print("one-token sampling", "MATCHES the reported probabilities" if not bad else f"IS WRONG in {bad} situations")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
