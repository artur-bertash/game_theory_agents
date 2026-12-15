"""Same-situation comparison: does a smaller (quantized) model choose differently?

Whole games drift apart after a few moves, mixing real differences with luck. So
take every situation the LLM faced in one finished run, ask each model version
for P(cooperate) there, and compare. Measure the same model twice for the noise floor.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import axelrod as axl

from game_theory_agents.llm_entry import SELF, read_jsonl
from game_theory_agents.prompts import NEUTRAL, build_prompt

ACTION = {"C": axl.Action.C, "D": axl.Action.D}


def situations(matches: list[dict]) -> list[dict]:
    """Every distinct (my history, their history) the LLM faced, with how often it came up."""
    counts: dict[tuple[str, str], int] = {}
    for m in matches:
        sides = [(m["llm_moves"], m["opp_moves"])]
        if m["opponent"] == SELF:  # the copy faced its own situations too
            sides.append((m["opp_moves"], m["llm_moves"]))
        for mine, theirs in sides:
            for t in range(len(mine)):
                counts[(mine[:t], theirs[:t])] = counts.get((mine[:t], theirs[:t]), 0) + 1
    return [{"mine": a, "theirs": b, "count": n} for (a, b), n in counts.items()]


def measure(client, todo: list[dict], out: Path, layout: str = "original", workers: int = 64) -> int:
    """Append P(cooperate) for each situation to `out`; resumes. Returns how many failed."""
    if not todo:
        raise ValueError("no situations: is the source run there?")
    done = {(r["mine"], r["theirs"]) for r in read_jsonl(out)}
    lock = threading.Lock()

    def one(s: dict) -> bool:
        prompt = build_prompt([ACTION[a] for a in s["mine"]], [ACTION[a] for a in s["theirs"]], NEUTRAL, layout)
        try:
            probs = client.lean(prompt, NEUTRAL.system, NEUTRAL.choices)
        except Exception as e:  # noqa: BLE001 - rerun to retry
            print(f"  failed: {type(e).__name__}: {e}")
            return False
        with lock, out.open("a") as f:
            f.write(json.dumps({**s, "p_coop": probs and probs[NEUTRAL.coop]}) + "\n")
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, [s for s in todo if (s["mine"], s["theirs"]) not in done])).count(False)


def compare(base: list[dict], other: list[dict], confident: float = 0.8) -> dict:
    """How `other` differs from `base`, weighted by how often each situation came up. A flip counts only
    where `base` was confident (P >= `confident` one way) and `other` prefers the opposite move."""
    b = {(r["mine"], r["theirs"]): r for r in base if r["p_coop"] is not None}
    pairs = [(b[k], r["p_coop"]) for r in other if r["p_coop"] is not None and (k := (r["mine"], r["theirs"])) in b]
    if not pairs:
        raise ValueError("no situations in common")

    def wmean(selected, value):
        w = sum(x["count"] for x, _ in selected)
        return sum(value(x, y) * x["count"] for x, y in selected) / w if w else None

    sure = [(x, y) for x, y in pairs if max(x["p_coop"], 1 - x["p_coop"]) >= confident]
    after_d = [(x, y) for x, y in pairs if x["theirs"].endswith("D")]
    return {
        "situations": len(pairs),
        "unknown": len(other) - len(pairs),  # neither A nor B in the top 20 tokens, or not in base
        "mean_abs_diff": wmean(pairs, lambda x, y: abs(x["p_coop"] - y)),
        "p_coop": {"base": wmean(pairs, lambda x, y: x["p_coop"]), "other": wmean(pairs, lambda x, y: y)},
        "p_coop_after_their_D": {"base": wmean(after_d, lambda x, y: x["p_coop"]),  # lower = retaliates more
                                 "other": wmean(after_d, lambda x, y: y)},
        "flip_rate": wmean(sure, lambda x, y: float((x["p_coop"] >= 0.5) != (y >= 0.5))),
        "flip_examples": [{"mine": x["mine"][-10:], "theirs": x["theirs"][-10:], "base": round(x["p_coop"], 3),
                           "other": round(y, 3)} for x, y in sure if (x["p_coop"] >= 0.5) != (y >= 0.5)][:10],
    }
