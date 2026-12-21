"""Did 4-bit or 8-bit change how the model plays? Each difference is shown next to the 16-bit model's own noise.

    uv run python scripts/quant_report.py [results/gpu/quant]

Two views:
- tournaments: cooperation and score per move in every repeat. A real effect must exceed the spread between
  repeats of the same model; "t" is the difference over its standard error (3 repeats each: be strict, |t| > 4).
- same situations: P(cooperate) of each version in the situations the 16-bit model met, against bf16 measured
  twice (see leans.compare for the interval and what counts as a flip).
"""

import json
import sys
from pathlib import Path

import numpy as np

from game_theory_agents.leans import compare
from game_theory_agents.llm_entry import load_matches, read_jsonl

VERSIONS = ("bf16", "fp8", "int4")


def tournament(run: Path) -> dict | None:
    m = load_matches(run) if (run / "summary.json").exists() else []
    if not m:
        return None
    n = np.array([x["length"] for x in m], float)
    s = json.loads((run / "summary.json").read_text())
    return {"matches": len(m), "coop": float(np.dot([x["coop_rate"] for x in m], n) / n.sum()),
            "score": float(sum(x["llm_score"] for x in m) / n.sum()), "calls_per_s": s["calls_per_s"], "invalid": s["invalid"]}


def main() -> int:
    q = Path(sys.argv[1] if len(sys.argv) > 1 else "results/gpu/quant")
    out = {"tournaments": {}, "same_situations": {}}
    for v in VERSIONS:
        runs = [r for p in sorted(q.glob(f"{v}-r*")) if (r := tournament(p))]
        out["tournaments"][v] = runs
        for i, r in enumerate(runs, 1):
            print(f"{v:5} run {i}: coop {r['coop']:.3f}  score {r['score']:.3f}  {r['calls_per_s']} calls/s  invalid {r['invalid']}")
    base = out["tournaments"]["bf16"]
    for v in VERSIONS[1:]:
        runs = out["tournaments"][v]
        if len(base) > 1 and len(runs) > 1:
            for key in ("coop", "score"):
                a, c = [r[key] for r in base], [r[key] for r in runs]
                se = np.sqrt(np.var(a, ddof=1) / len(a) + np.var(c, ddof=1) / len(c))
                print(f"{v} - bf16 {key}: {np.mean(c) - np.mean(a):+.3f}  (t {(np.mean(c) - np.mean(a)) / se:+.1f})")
    leans = q / "leans"
    for label, a, c in [("noise floor", "bf16", "bf16-again"), ("float16 control", "bf16", "fp16"), ("fp8", "bf16", "fp8"), ("int4", "bf16", "int4"),
                        ("fp8, append prompt", "bf16-append", "fp8-append"), ("int4, append prompt", "bf16-append", "int4-append"),
                        ("append prompt itself", "bf16", "bf16-append"),
                        # B = cooperate: a real shift toward cooperating survives this; a pull toward the letter A reverses
                        ("letters swapped itself", "bf16", "bf16-swap"), ("int4, letters swapped", "bf16-swap", "int4-swap")]:
        if (leans / f"{a}.jsonl").exists() and (leans / f"{c}.jsonl").exists():
            d = compare(read_jsonl(leans / f"{a}.jsonl"), read_jsonl(leans / f"{c}.jsonl"))
            out["same_situations"][label] = d
            lo, hi = d["shift_95"]
            print(f"{label:21} P(coop) {d['base']:.3f} shift {d['shift']:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
                  f"|change| {d['abs_change']:.4f}  flips {d['flip_rate']:.2%}  n {d['situations']}")
    (q / "report.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
