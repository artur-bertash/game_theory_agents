"""Every headline number in one place, recomputed from the result files: results/findings.json.

    uv run python scripts/findings.py
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from game_theory_agents.llm_entry import load_matches, rank_entry  # noqa: E402
from game_theory_agents.second_tournament import cached_second_tournament  # noqa: E402

R = Path("results")


def read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def play(run: Path, originals) -> dict | None:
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
            "calls_per_s": s.get("calls_per_s"), "model": s.get("model"),
            "rank": [n for n, _ in rank_entry(m, originals)].index("LLM") + 1 if len(m) == 320 else None}


def mean_runs(runs: list[dict]) -> dict:
    keys = ("coop", "score", "opp_score", "defects_first", "calls_per_s")
    return {"runs": len(runs), "model": runs[0]["model"], "ranks": [r["rank"] for r in runs],
            **{k: float(np.mean([r[k] for r in runs])) for k in keys},
            **{f"{k}_range": [min(r[k] for r in runs), max(r[k] for r in runs)] for k in ("coop", "score")}}


def main() -> int:
    out = {}
    originals = cached_second_tournament(seed=0)  # the ranks below are against this table
    if t2 := read(R / "second_tournament" / "summary.json"):  # how close is the replica to the 1980 paper?
        rows = [r for r in t2["rows"] if r.get("paper_score") is not None]
        tft = next(r for r in t2["rows"] if r["strategy"] == "k92r")
        out["replica_of_1980"] = {"seeds": t2["seeds"], "tft_score": tft["mean_score"], "tft_paper": tft["paper_score"],
                                  "tft_win_rate": tft["win_rate"], "tft_win_rate_paper": 0.63,
                                  "max_abs_diff_vs_paper": max(abs(r["mean_score"] - r["paper_score"]) for r in rows),
                                  "strategies_with_paper_score": len(rows)}
    g = R / "gpu"
    ladder = {}  # name-<unix time>; same 64 games of 63 moves on one server
    for d in sorted((g / "ladder").glob("*-[0-9]*"), key=lambda p: p.name.rsplit("-", 1)[1]):
        if (sm := read(d / "summary.json")):
            ladder[d.name.rsplit("-", 1)[0]] = sm["calls_per_s"]
    if ladder:
        out["speed_ladder_calls_per_s"] = ladder
        if "prefix-cache" in ladder and "one-token" in ladder:  # stock vLLM (64 games at once, prefix cache on) vs ours
            out["speedup_one_token_vs_stock_vllm"] = ladder["one-token"] / ladder["prefix-cache"]
    speed = {}  # checks session: stock vLLM vs one-token, 3 interleaved repeats each, on one L4
    for d in sorted((g / "speed-l4").glob("*-r[0-9]-[0-9]*")):
        if (sm := read(d / "summary.json")):
            speed.setdefault(d.name.split("-r")[0], []).append(sm["calls_per_s"])
    if {"stock", "one-token"} <= speed.keys():
        out["speed_l4_calls_per_s"] = speed
        out["speedup_one_token_vs_stock_l4"] = float(np.median(speed["one-token"]) / np.median(speed["stock"]))
    out["tournaments"] = {}
    for v in ("bf16", "fp8", "int4"):
        runs = [r for p in sorted((g / "quant").glob(f"{v}-r*")) if (r := play(p, originals))]
        if runs:
            out["tournaments"][v] = mean_runs(runs)
    if (h := play(R / "entry" / "haiku-neutral", originals)):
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
    bench = next((f for f in (g / "kernel" / "bench-marlin.json", g / "kernel" / "bench-v3.json") if f.exists()), None)
    if bench:
        b = json.loads(bench.read_text())
        small = [r for r in b["rows"] if r["M"] <= 16]
        out["kernel"] = {"gpu": b["gpu"], "copy_GBps": b["copy_GBps"],
                         "speedup_vs_cublas_batch_le_16": [min(r["speedup_vs_cublas"] for r in small), max(r["speedup_vs_cublas"] for r in small)],
                         "best_GBps": max(r["GBps_triton"] for r in b["rows"]),
                         "speedup_vs_cublas_batch_4096": [r["speedup_vs_cublas"] for r in b["rows"] if r["M"] == 4096],
                         "max_rel_err": max(r["max_rel_err"] for r in b["rows"]), "file": bench.name}
        if all("triton_vs_marlin" in r for r in b["rows"]):  # > 1: ours is faster than vLLM's Marlin
            out["kernel"]["vs_marlin_batch_le_16"] = [min(r["triton_vs_marlin"] for r in small), max(r["triton_vs_marlin"] for r in small)]
            out["kernel"]["vs_marlin_by_batch"] = {m: float(np.median([r["triton_vs_marlin"] for r in b["rows"] if r["M"] == m]))
                                                   for m in sorted({r["M"] for r in b["rows"]})}
    if (g / "costs.jsonl").exists():  # one line per GPU server, kept by hand: hours x on-demand price, not the bill
        out["gpu_usd_estimate"] = sum(json.loads(line).get("usd", 0) for line in open(g / "costs.jsonl"))
    if "haiku" in out:
        out["haiku_usd"] = read(R / "entry" / "haiku-neutral" / "summary.json")["cost_usd"]
    (R / "findings.json").write_text(json.dumps(out, indent=2, default=float))
    t = out["tournaments"]
    for v, r in t.items():
        print(f"{v:5} coop {r['coop']:.3f} score {r['score']:.3f} ranks {r['ranks']} {r['calls_per_s']:.1f} calls/s ({r['runs']} runs)")
    if "haiku" in out:
        print(f"haiku rank {out['haiku']['rank']}, ${out['haiku_usd']:.2f}")
    if "speedup_one_token_vs_stock_l4" in out:
        print(f"one-token vs stock vLLM on the L4 (median of 3): {out['speedup_one_token_vs_stock_l4']:.2f}x")
    if "speedup_one_token_vs_stock_vllm" in out:
        print(f"one-token vs stock vLLM: {out['speedup_one_token_vs_stock_vllm']:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
