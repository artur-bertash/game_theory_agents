"""Same-situation comparison: does a smaller (quantized) model choose differently?

Whole games drift apart after a few moves, mixing real differences with luck. So
take every situation the LLM faced in one finished run, ask each model version
for P(cooperate) there, and compare. Measure the same model twice for the noise floor.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from game_theory_agents.llm_entry import SELF, read_jsonl
from game_theory_agents.prompts import ACTION, NEUTRAL, PromptStyle, build_prompt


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


def measure(client, todo: list[dict], out: Path, layout: str = "original", workers: int = 64,
            style: PromptStyle = NEUTRAL) -> int:
    """Append P(cooperate) for each situation to `out`; resumes. Returns how many failed."""
    if not todo:
        raise ValueError("no situations: is the source run there?")
    done = {(r["mine"], r["theirs"]) for r in read_jsonl(out)}
    lock = threading.Lock()

    def one(s: dict) -> bool:
        prompt = build_prompt([ACTION[a] for a in s["mine"]], [ACTION[a] for a in s["theirs"]], style, layout)
        try:
            probs = client.lean(prompt, style.system, style.choices)
        except Exception as e:  # noqa: BLE001 - rerun to retry
            print(f"  failed: {type(e).__name__}: {e}")
            return False
        with lock, out.open("a") as f:
            f.write(json.dumps({**s, "p_coop": probs and probs[style.coop]}) + "\n")
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, [s for s in todo if (s["mine"], s["theirs"]) not in done])).count(False)


CONFIDENT = 0.8  # a decision "flips" only where the base model chose with P >= this and the other model chose the opposite


def compare(base: list[dict], other: list[dict], seed: int = 0) -> dict:
    """How `other` differs from `base` in the situations both measured, weighted by how often each came up.
    shift_95 resamples groups of situations that share their first 8 rounds (one game's situations are not
    independent). flip_rate: share of the confident situations (see CONFIDENT) where `other` picks the other move."""
    b = {(r["mine"], r["theirs"]): r for r in base if r["p_coop"] is not None}
    rows = [(k, b[k]["count"], b[k]["p_coop"], r["p_coop"]) for r in other
            if r["p_coop"] is not None and (k := (r["mine"], r["theirs"])) in b]
    if not rows:
        raise ValueError("no situations in common")
    w, x, y = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
    group = np.unique([k[0][:8] + "|" + k[1][:8] for k, *_ in rows], return_inverse=True)[1]
    gw, gd = np.bincount(group, w), np.bincount(group, w * (y - x))
    picks = np.random.default_rng(seed).integers(len(gw), size=(2000, len(gw)))
    boot = gd[picks].sum(1) / gw[picks].sum(1)
    sure = np.maximum(x, 1 - x) >= CONFIDENT
    flipped = sure & ((x >= 0.5) != (y >= 0.5))
    after_d = np.array([k[1].endswith("D") for k, *_ in rows])
    return {
        "situations": len(rows),
        "unknown": len(other) - len(rows),  # neither A nor B in the top 20 tokens, or not in base
        "base": float(np.average(x, weights=w)),
        "other": float(np.average(y, weights=w)),
        "shift": float(np.average(y - x, weights=w)),  # > 0: more cooperative
        "shift_95": [float(q) for q in np.percentile(boot, [2.5, 97.5])],
        "abs_change": float(np.average(abs(y - x), weights=w)),
        "flip_rate": float(np.average(flipped[sure], weights=w[sure])) if sure.any() else None,
        "p_coop_after_their_D": {"base": float(np.average(x[after_d], weights=w[after_d])),  # lower = retaliates more
                                 "other": float(np.average(y[after_d], weights=w[after_d]))} if after_d.any() else None,
        "flip_examples": [{"mine": k[0][-10:], "theirs": k[1][-10:], "base": round(bx, 3), "other": round(oy, 3)}
                          for (k, _, bx, oy), f in zip(rows, flipped) if f][:10],
    }
