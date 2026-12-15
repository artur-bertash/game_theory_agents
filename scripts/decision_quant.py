"""Does 4-bit change an open model's decisions, and can a smarter 4-bit keep them?

Situations come from a finished tournament run. Calibration and test situations
are disjoint. Compares, against the bf16 model, on the test situations:
- noise floor: bf16 again with a different batch size (arithmetic order only)
- 4-bit everywhere (round to nearest, group 128)
- 4-bit with k whole blocks kept at 8 bits, chosen three ways at the same size:
  decision-sensitive (ours: blocks whose 4-bit version moves the decision margin
  most on calibration situations), random blocks, and first + last blocks (a
  common rule of thumb)

    uv run --group research python scripts/decision_quant.py --model Qwen/Qwen3-1.7B \
        --run-dir results/entry/haiku-neutral --out results/inside/qwen3-1.7b-quant.json
"""

import argparse
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")

from game_theory_agents.inside import load, margins  # noqa: E402
from game_theory_agents.leans import situations  # noqa: E402
from game_theory_agents.llm_entry import load_matches  # noqa: E402
from game_theory_agents.quant import Quantized, average_bits, linear_layers, mixed_plan  # noqa: E402

CONFIDENT = math.log(0.8 / 0.2)  # |margin| at which P(choice) >= 0.8


def compare(base: torch.Tensor, other: torch.Tensor, theirs_last: list[str]) -> dict:
    sure = base.abs() >= CONFIDENT
    flipped = sure & ((base > 0) != (other > 0))
    after_d = torch.tensor([t == "D" for t in theirs_last])
    pb, po = torch.sigmoid(base), torch.sigmoid(other)
    return {
        "mean_abs_margin_change": float((base - other).abs().mean()),
        "mean_margin_shift": float((other - base).mean()),  # > 0: pushed toward cooperating
        "mean_abs_p_change": float((pb - po).abs().mean()),
        "confident": int(sure.sum()),
        "flips": int(flipped.sum()),
        "flip_rate": float(flipped.sum() / sure.sum()) if sure.any() else None,
        "p_coop": [float(pb.mean()), float(po.mean())],
        "p_coop_after_their_D": [float(pb[after_d].mean()), float(po[after_d].mean())] if after_d.any() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--calib", type=int, default=128)
    parser.add_argument("--test", type=int, default=512)
    parser.add_argument("--keep", type=int, nargs="+", default=[2, 4], help="blocks kept at 8 bits")
    parser.add_argument("--randoms", type=int, default=3, help="random block choices to compare against")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--types-only", action="store_true", help="stop after the 8-bit and per-layer-type checks")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pool = situations(load_matches(args.run_dir))
    pool = [s for s in pool if s["mine"]] + [s for s in pool if not s["mine"]][:1]  # round 1 is one situation
    rng.shuffle(pool)
    calib, test = pool[:args.calib], pool[args.calib:args.calib + args.test]
    theirs_last = [s["theirs"][-1:] for s in test]
    model, tok = load(args.model)
    n_blocks = len(model.model.layers)
    layers = linear_layers(model)
    block_of = {name: int(name.split("layers.")[1].split(".")[0]) for name in layers}
    t0 = time.time()

    def run(sits, batch=args.batch, mass=None):
        return margins(model, tok, sits, batch=batch, mass=mass)

    mass = {"bf16": [], "rtn4": []}  # probability on A or B at all: low means the decision is not the model's answer
    base_test, base_calib = run(test, mass=mass["bf16"]), run(calib)
    out = {"model": args.model, "situations": {"pool": len(pool), "calib": len(calib), "test": len(test)},
           "noise_floor": compare(base_test, run(test, batch=max(1, args.batch // 2)), theirs_last)}
    with Quantized(model, mixed_plan(model, [])):
        out["rtn4"] = compare(base_test, run(test, mass=mass["rtn4"]), theirs_last)
    out["mass_on_choices"] = {k: sum(v) / len(v) for k, v in mass.items()}
    print(f"probability on A or B: {out['mass_on_choices']}", file=sys.stderr, flush=True)
    with Quantized(model, {n: 8 for n in layers}):  # sanity: 8 bits everywhere should sit near the floor
        out["rtn8"] = compare(base_test, run(test), theirs_last)
    out["by_type"] = {}  # which kind of layer carries the damage: 4 bits in that type only, in every block
    for kind in sorted({n.rsplit(".", 1)[1] for n in layers}):
        with Quantized(model, {n: 4 for n in layers if n.endswith("." + kind)}):
            out["by_type"][kind] = compare(base_test, run(test), theirs_last)
        print(f"  {kind}: margin change {out['by_type'][kind]['mean_abs_margin_change']:.3f}", file=sys.stderr, flush=True)
    if args.types_only:
        args.out.write_text(json.dumps(out, indent=2))
        return 0
    print(f"[{time.time() - t0:.0f}s] floor flips {out['noise_floor']['flip_rate']}, 4-bit flips {out['rtn4']['flip_rate']}",
          file=sys.stderr)

    sensitivity = []  # how far quantizing one block alone moves the margin on calibration situations
    for b in range(n_blocks):
        with Quantized(model, {n: 4 for n in layers if block_of[n] == b}):
            sensitivity.append(float((run(calib) - base_calib).abs().mean()))
        print(f"  block {b}: {sensitivity[-1]:.3f}", file=sys.stderr, flush=True)
    out["block_sensitivity"] = sensitivity
    print(f"[{time.time() - t0:.0f}s] sensitivity {[round(s, 3) for s in sensitivity]}", file=sys.stderr)

    by_sensitivity = sorted(range(n_blocks), key=lambda b: -sensitivity[b])
    out["mixed"] = []
    for k in args.keep:
        choices = {"sensitive": by_sensitivity[:k], "first_last": list(range(k // 2)) + list(range(n_blocks - (k - k // 2), n_blocks))}
        for r in range(args.randoms):
            choices[f"random{r}"] = rng.sample(range(n_blocks), k)
        for label, blocks in choices.items():
            plan = mixed_plan(model, [n for n in layers if block_of[n] in blocks])
            with Quantized(model, plan):
                row = {"keep": k, "choice": label, "blocks": blocks, "avg_bits": average_bits(model, plan),
                       **compare(base_test, run(test), theirs_last)}
            out["mixed"].append(row)
            print(f"[{time.time() - t0:.0f}s] keep {k} {label:10} bits {row['avg_bits']:.2f} flips {row['flip_rate']}",
                  file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
