"""Every headline number in one place, recomputed from the result files: results/findings.json.

    uv run python scripts/findings.py
"""

import json
import sys
from pathlib import Path

import numpy as np

from game_theory_agents.llm_entry import load_matches

R = Path("results")


def play(run: Path) -> dict | None:
    if not (run / "summary.json").exists():
        return None
    m = load_matches(run)
    n = sum(x["length"] for x in m)
    after = {}
    for x in m:
        a, b = x["llm_moves"], x["opp_moves"]
        for t in range(1, len(a)):
            c = after.setdefault(a[t - 1] + b[t - 1], [0, 0])
            c[0] += a[t] == "C"
            c[1] += 1
    s = json.loads((run / "summary.json").read_text())
    return {"games": len(m), "coop": sum(x["coop_rate"] * x["length"] for x in m) / n,
            "score": sum(x["llm_score"] for x in m) / n, "opp_score": sum(x["opp_score"] for x in m) / n,
            "defects_first": sum(x["defected_first"] for x in m) / len(m),
            "coop_after": {k: v[0] / v[1] for k, v in sorted(after.items())},
            "calls_per_s": s.get("calls_per_s"), "rank": s.get("rank")}


def mean_runs(runs: list[dict]) -> dict:
    keys = ("coop", "score", "opp_score", "defects_first", "calls_per_s")
    return {"runs": len(runs), **{k: float(np.mean([r[k] for r in runs])) for k in keys},
            **{f"{k}_range": [min(r[k] for r in runs), max(r[k] for r in runs)] for k in ("coop", "score")}}


def main() -> int:
    out = {}
    g = R / "gpu"
    ladder = {}
    for d in sorted((g / "ladder").glob("*-17*"), key=lambda p: p.name.rsplit("-", 1)[1]):
        if (d / "summary.json").exists():
            ladder[d.name.rsplit("-", 1)[0]] = json.loads((d / "summary.json").read_text())["calls_per_s"]
    if ladder:
        out["speed_ladder_calls_per_s"] = ladder
        out["speedup_best_vs_baseline"] = max(ladder.values()) / ladder["baseline"]
    out["tournaments"] = {}
    for v in ("bf16", "fp8", "int4"):
        runs = [r for p in sorted((g / "quant").glob(f"{v}-r*")) if (r := play(p))]
        if runs:
            out["tournaments"][v] = mean_runs(runs)
    if (h := play(R / "entry" / "haiku-neutral")):
        out["haiku"] = h
    rep = g / "quant" / "report.json"
    if rep.exists():
        out["same_situations"] = json.loads(rep.read_text())["same_situations"]
    rep4 = g / "quant-4b" / "report.json"
    if rep4.exists():
        out["same_situations_4b"] = json.loads(rep4.read_text())["same_situations"]
    for name in ("quant", "probe", "controls", "awq"):
        f = g / "inside" / f"{name}.json"
        if f.exists():
            out[f"inside_{name}"] = json.loads(f.read_text())
    bench = g / "kernel" / "bench-v3.json"
    if bench.exists():
        b = json.loads(bench.read_text())
        small = [r for r in b["rows"] if r["M"] <= 16]
        out["kernel"] = {"gpu": b["gpu"], "copy_GBps": b["copy_GBps"],
                         "speedup_vs_cublas_batch_le_16": [min(r["speedup_vs_cublas"] for r in small), max(r["speedup_vs_cublas"] for r in small)],
                         "best_GBps": max(r["GBps_triton"] for r in b["rows"]),
                         "speedup_vs_cublas_batch_4096": [r["speedup_vs_cublas"] for r in b["rows"] if r["M"] == 4096],
                         "max_rel_err": max(r["max_rel_err"] for r in b["rows"])}
    costs = [json.loads(line) for line in open(g / "costs.jsonl")]
    out["gpu_usd"] = sum(c.get("usd", 0) for c in costs)
    out["haiku_usd"] = json.loads((R / "entry" / "haiku-neutral" / "summary.json").read_text())["cost_usd"]
    (R / "findings.json").write_text(json.dumps(out, indent=2, default=float))
    t = out["tournaments"]
    for v, r in t.items():
        print(f"{v:5} coop {r['coop']:.3f} score {r['score']:.3f} {r['calls_per_s']:.1f} calls/s ({r['runs']} runs)")
    print(f"speedup {out.get('speedup_best_vs_baseline', 0):.1f}x  gpu ${out['gpu_usd']:.2f}  haiku ${out['haiku_usd']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
