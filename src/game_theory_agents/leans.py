"""Same-situation comparison: does a smaller (quantized) model choose differently?

Games played by two models drift apart after a few moves, so comparing whole
games mixes real differences with luck. Instead, take every situation (both
histories so far) the LLM faced in one finished run, ask each model for its
probability of cooperating there, and compare the probabilities directly.

Run the same model twice first: GPU arithmetic is not exactly repeatable, so
that comparison is the noise floor any real difference must clear.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import axelrod as axl

from game_theory_agents.llm_entry import SELF, read_jsonl
from game_theory_agents.prompts import STYLES, build_prompt

C, D = axl.Action.C, axl.Action.D
ACTION = {"C": C, "D": D}


def situations(matches: list[dict]) -> list[dict]:
    """Every distinct (my history, their history) the LLM faced, with how often it came up."""
    counts: dict[tuple[str, str], int] = {}
    for m in matches:
        sides = [(m["llm_moves"], m["opp_moves"])]
        if m["opponent"] == SELF:  # the copy faced its own situations too
            sides.append((m["opp_moves"], m["llm_moves"]))
        for mine, theirs in sides:
            for t in range(len(mine)):
                key = (mine[:t], theirs[:t])
                counts[key] = counts.get(key, 0) + 1
    return [{"mine": a, "theirs": b, "count": n} for (a, b), n in sorted(counts.items(), key=lambda kv: len(kv[0][0]))]


def measure(client, todo: list[dict], out: Path, style: str = "neutral", layout: str = "original",
            workers: int = 64) -> int:
    """Write P(cooperate) for each situation to `out` (one JSON line each). Resumes. Returns how many failed."""
    st = STYLES[style]
    done = {(r["mine"], r["theirs"]) for r in read_jsonl(out)}
    lock = threading.Lock()

    def one(s: dict) -> bool:
        prompt = build_prompt([ACTION[a] for a in s["mine"]], [ACTION[a] for a in s["theirs"]], st, layout)
        try:
            probs = client.lean(prompt, st.system, st.choices)
        except Exception as e:  # noqa: BLE001 - one failure must not stop the rest; rerun to retry
            print(f"  failed: {type(e).__name__}: {e}")
            return False
        row = {**s, "p_coop": None if probs is None else probs[st.coop]}
        with lock, out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, [s for s in todo if (s["mine"], s["theirs"]) not in done]))
    return results.count(False)


def compare(base: list[dict], other: list[dict], confident: float = 0.8) -> dict:
    """How `other` differs from `base` on the same situations, weighted by how often each came up.

    A flip counts only where `base` was confident (P >= `confident` one way) and
    `other` prefers the opposite move, so near 50/50 wobbles are not flips.
    """
    b = {(r["mine"], r["theirs"]): r for r in base if r["p_coop"] is not None}
    pairs = [(b[k], r) for r in other if r["p_coop"] is not None and (k := (r["mine"], r["theirs"])) in b]
    if not pairs:
        raise ValueError("no situations in common")
    weight = sum(x["count"] for x, _ in pairs)

    def wmean(values):
        return sum(v * x["count"] for v, (x, _) in zip(values, pairs)) / weight

    sure = [(x, y) for x, y in pairs if max(x["p_coop"], 1 - x["p_coop"]) >= confident]
    flips = [(x, y) for x, y in sure if (x["p_coop"] >= 0.5) != (y["p_coop"] >= 0.5)]

    def after(move):  # situations right after the other player chose `move`
        sel = [(x, y) for x, y in pairs if x["theirs"].endswith(move)]
        w = sum(x["count"] for x, _ in sel)
        if not w:
            return None
        return {"base": sum(x["p_coop"] * x["count"] for x, _ in sel) / w,
                "other": sum(y["p_coop"] * x["count"] for x, y in sel) / w}

    return {
        "situations": len(pairs),
        "mean_abs_diff": wmean([abs(x["p_coop"] - y["p_coop"]) for x, y in pairs]),
        "mean_p_coop": {"base": wmean([x["p_coop"] for x, _ in pairs]), "other": wmean([y["p_coop"] for _, y in pairs])},
        "confident_situations": len(sure),
        "flips": len(flips),
        "flip_rate": len(flips) / len(sure) if sure else None,
        "p_coop_after_their_D": after("D"),  # lower = retaliates more
        "p_coop_after_their_C": after("C"),
        "flip_examples": [{"mine": x["mine"][-10:], "theirs": x["theirs"][-10:],
                           "base": round(x["p_coop"], 3), "other": round(y["p_coop"], 3)} for x, y in flips[:10]],
    }
