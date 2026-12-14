"""Pilot: one LLM vs a few original Fortran strategies at all five game lengths.

Measures real cost per move, invalid-reply rate, latency, and first behaviour
stats, then projects the cost of a full tournament-2 entry.

Usage: uv run python scripts/llm_pilot.py --temperature 1.0
Resume an interrupted run: add --run-dir results/pilot/<timestamp>
"""

import argparse
import json
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import axelrod as axl  # noqa: E402

from game_theory_agents.bedrock import haiku_routes, sonnet_routes  # noqa: E402
from game_theory_agents.fortran import load_fortran  # noqa: E402
from game_theory_agents.llm_player import LLMPlayer, MoveLog  # noqa: E402
from game_theory_agents.prompts import STYLES  # noqa: E402
from game_theory_agents.second_tournament import LENGTHS  # noqa: E402

C, D = axl.Action.C, axl.Action.D
# TFT (1st), Friedman/grudger (deterministic, never forgives), Champion (2nd in 1980),
# Hotz (last in 1980), RANDOM.
PILOT_OPPONENTS = ["k92r", "k34r", "k61r", "k36r", "krandomc"]
FULL_TOURNAMENT_MOVES = sum(LENGTHS) * (63 + 2)  # 63 originals + self-play (LLM on both sides)


def behaviour(llm_moves, opp_moves) -> dict:
    """Axelrod-style traits from one match, from the LLM's point of view."""
    after_their_d = [llm_moves[t] for t in range(1, len(llm_moves)) if opp_moves[t - 1] == D]
    # forgiveness: they defected then cooperated; does the LLM cooperate the round after?
    after_return = [llm_moves[t] for t in range(2, len(llm_moves))
                    if opp_moves[t - 2] == D and opp_moves[t - 1] == C]
    first_d_llm = next((t for t, m in enumerate(llm_moves) if m == D), None)
    first_d_opp = next((t for t, m in enumerate(opp_moves) if m == D), None)
    return {
        "coop_rate": float(np.mean([m == C for m in llm_moves])),
        "defected_first": first_d_llm is not None and (first_d_opp is None or first_d_llm < first_d_opp),
        "retaliation": float(np.mean([m == D for m in after_their_d])) if after_their_d else None,
        "forgiveness": float(np.mean([m == C for m in after_return])) if after_return else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["haiku", "sonnet"], default="haiku")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--style", choices=sorted(STYLES), default="neutral")
    parser.add_argument("--workers", type=int, default=2)  # the quota is the limit; few at once = less lost on a crash
    parser.add_argument("--opponents", nargs="+", default=PILOT_OPPONENTS)
    parser.add_argument("--out", type=Path, default=Path("results/pilot"))
    parser.add_argument("--run-dir", type=Path, help="resume this run (skips finished matches)")
    args = parser.parse_args()

    axlf = load_fortran()
    run_dir = args.run_dir or args.out / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    matches_file = run_dir / "matches.jsonl"
    done = {(m["opponent"], m["length"]) for m in map(json.loads, matches_file.open())} if matches_file.exists() else set()
    log = MoveLog(path=run_dir / "moves.jsonl")
    backend = haiku_routes() if args.model == "haiku" else sonnet_routes()
    write_lock = threading.Lock()

    jobs = []
    for name in args.opponents:
        for length in LENGTHS:
            if (name, length) in done:
                continue
            llm = LLMPlayer(backend, label="LLM", temperature=args.temperature, log=log, style=args.style)
            jobs.append((name, length, llm, axlf.Player(name)))

    def play(job):
        try:
            return play_one(job)
        except Exception as e:  # one failed match must not kill the others; resume replays it
            print(f"  FAILED {job[0]} len {job[1]}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return None

    def play_one(job):
        name, length, llm, opp = job
        match = axl.Match((llm, opp), turns=length, seed=length)
        moves = match.play()
        mine, theirs = [m[0] for m in moves], [m[1] for m in moves]
        s_mine, s_theirs = match.final_score()
        print(f"  {name:9} len {length:3}: LLM {s_mine/length:.2f}/move, {name} {s_theirs/length:.2f}/move", file=sys.stderr, flush=True)
        row = {"opponent": name, "length": length, "llm_score": int(s_mine), "opp_score": int(s_theirs),
               "llm_moves": "".join("A" if m == C else "B" for m in mine),
               "opp_moves": "".join("A" if m == C else "B" for m in theirs),
               **behaviour(mine, theirs)}
        with write_lock, matches_file.open("a") as f:  # checkpoint: one line per finished match
            f.write(json.dumps(row) + "\n")
        return row

    print(f"{len(done)} matches already done, {len(jobs)} to play -> {run_dir}", file=sys.stderr, flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = list(pool.map(play, jobs)).count(None)
    wall = time.time() - t0

    if not matches_file.exists():
        print("no match finished; rerun with --run-dir to resume", file=sys.stderr)
        return 1
    # Totals come from the files, so they include earlier (resumed) sessions and
    # the cost of matches that were interrupted and replayed.
    matches = [json.loads(line) for line in matches_file.open()]
    calls = [json.loads(line) for line in (run_dir / "moves.jsonl").open()]
    moves = sum(m["length"] for m in matches)
    cost = sum(c["usd"] for c in calls)
    invalid = sum(c["action"] is None for c in calls)  # older logs used A/B, newer C/D; both non-null
    latencies = [c["ms"] for c in calls]
    summary = {
        "model": args.model, "style": args.style, "temperature": args.temperature, "moves": moves, "wall_s_this_session": round(wall, 1),
        "api_calls": len(calls), "invalid": invalid,
        "input_tokens": sum(c["in"] for c in calls), "output_tokens": sum(c["out"] for c in calls),
        "cost_usd": round(cost, 4),
        "cost_per_move_usd": cost / moves,
        "projected_full_tournament_usd": round(cost / moves * FULL_TOURNAMENT_MOVES, 2),
        "latency_ms_p50": float(np.percentile(latencies, 50)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "matches": matches,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item()))

    print(f"\n{'opponent':9} {'LLM/move':>8} {'opp/move':>8} {'coop':>5} {'retal':>6} {'forgive':>7} {'defected first':>14}")
    for name in args.opponents:
        ms = [m for m in matches if m["opponent"] == name]
        if not ms:
            print(f"{name:9} (no finished matches)")
            continue
        n = sum(m["length"] for m in ms)
        def avg(key):
            vals = [m[key] for m in ms if m[key] is not None]
            return f"{np.mean(vals):.2f}" if vals else "-"
        print(f"{name:9} {sum(m['llm_score'] for m in ms)/n:>8.2f} {sum(m['opp_score'] for m in ms)/n:>8.2f} "
              f"{sum(m['coop_rate'] * m['length'] for m in ms)/n:>5.2f} {avg('retaliation'):>6} {avg('forgiveness'):>7} "
              f"{sum(m['defected_first'] for m in ms):>11}/{len(ms)}")
    print(f"\nmoves {moves}, api calls {len(calls)}, invalid {invalid}")
    print(f"tokens in {summary['input_tokens']:,} out {summary['output_tokens']:,}; cost ${cost:.3f} "
          f"(${cost / moves * 1000:.3f} per 1k moves)")
    print(f"projected full tournament-2 entry ({FULL_TOURNAMENT_MOVES:,} moves): ${summary['projected_full_tournament_usd']}")
    print(f"latency p50 {summary['latency_ms_p50']:.0f} ms, p95 {summary['latency_ms_p95']:.0f} ms; wall {wall:.0f}s")
    print(f"saved {run_dir}")
    return 1 if failed else 0  # non-zero makes the server restart and resume


if __name__ == "__main__":
    sys.exit(main())
