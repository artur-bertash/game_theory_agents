"""Did 4-bit or 8-bit change how the model plays? Each difference is shown next to the 16-bit model's own noise.

    uv run python scripts/quant_report.py [results/gpu/quant]

Two views:
- tournaments: cooperation and score per move in every repeat. A real effect must exceed the spread between
  repeats of the same model; "t" is the difference over its standard error (3 repeats each: be strict, |t| > 4).
- same situations: P(cooperate) of each version in the situations the 16-bit model met, against bf16 measured
  twice. Intervals resample groups of situations that share their first 8 rounds.
"""

import json
import sys
from pathlib import Path

import numpy as np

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


def lean_diff(base: Path, other: Path, rng) -> dict | None:
    if not (base.exists() and other.exists()):
        return None
    b = {(r["mine"], r["theirs"]): r for r in read_jsonl(base) if r["p_coop"] is not None}
    rows = [(k, b[k]["count"], b[k]["p_coop"], r["p_coop"]) for r in read_jsonl(other)
            if r["p_coop"] is not None and (k := (r["mine"], r["theirs"])) in b]
    w, x, y = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
    # situations from one game share their opening, so resample openings, not single situations
    group = np.unique([r[0][0][:8] + "|" + r[0][1][:8] for r in rows], return_inverse=True)[1]
    gw, gd = np.bincount(group, w), np.bincount(group, w * (y - x))
    picks = rng.integers(len(gw), size=(2000, len(gw)))
    boot = gd[picks].sum(1) / gw[picks].sum(1)
    return {"situations": len(rows), "base": float(np.average(x, weights=w)), "shift": float(np.average(y - x, weights=w)),
            "shift_95": [float(q) for q in np.percentile(boot, [2.5, 97.5])],
            "abs_change": float(np.average(abs(y - x), weights=w)),
            "flips": float(np.average((x >= 0.5) != (y >= 0.5), weights=w))}


def main() -> int:
    q = Path(sys.argv[1] if len(sys.argv) > 1 else "results/gpu/quant")
    rng = np.random.default_rng(0)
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
                        ("append prompt itself", "bf16", "bf16-append")]:
        if d := lean_diff(leans / f"{a}.jsonl", leans / f"{c}.jsonl", rng):
            out["same_situations"][label] = d
            lo, hi = d["shift_95"]
            print(f"{label:21} P(coop) {d['base']:.3f} shift {d['shift']:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
                  f"|change| {d['abs_change']:.4f}  flips {d['flips']:.2%}  n {d['situations']}")
    (q / "report.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
