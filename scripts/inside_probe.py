"""Find the model's "cooperate vs defect" signal, steer with it, and see what 4-bit does to it.

1. Read: at each layer, a linear probe (ridge) on the last-position hidden state
   predicts the decision margin logit(A) - logit(B) on held-out situations (R^2).
2. Direction: per layer, mean hidden state after the opponent defected minus after
   it cooperated (the "they just betrayed me" direction).
3. Steer: add alpha * that direction (scaled to the layer's typical norm) during the
   forward pass and measure P(cooperate). If the curve is monotone and large, the
   direction is a real control knob, not just a correlate.
4. 4-bit: how much of the hidden-state error from 4-bit weights lies along the
   direction, compared with random directions of the same size.

    uv run --group research python scripts/inside_probe.py --model Qwen/Qwen3-1.7B \
        --run-dir results/entry/haiku-neutral --out results/inside/qwen3-1.7b-probe.json
"""

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")

from game_theory_agents.inside import load, margins  # noqa: E402
from game_theory_agents.leans import situations  # noqa: E402
from game_theory_agents.llm_entry import load_matches  # noqa: E402
from game_theory_agents.quant import Quantized, mixed_plan  # noqa: E402


def ridge_r2(x_train, y_train, x_test, y_test, lam=10.0) -> float:
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
    a, b = (x_train - mu) / sd, (x_test - mu) / sd
    w = torch.linalg.solve(a.T @ a + lam * torch.eye(a.shape[1]), a.T @ (y_train - y_train.mean()))
    pred = b @ w + y_train.mean()
    return float(1 - ((y_test - pred) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum())


class Steer:
    """Adds `vector` to the output of decoder block `layer` at every position."""

    def __init__(self, model, layer: int, vector: torch.Tensor):
        self.block, self.vector = model.model.layers[layer], vector.to(model.device, model.dtype)

    def __enter__(self):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                return (output[0] + self.vector, *output[1:])
            return output + self.vector
        self.handle = self.block.register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def split_nulls(x: torch.Tensor, n: int, g: torch.Generator) -> torch.Tensor:
    """Unit directions between two random halves of the same states: the fair baseline for
    `directions`, since they live in the same high-variance subspace."""
    out = []
    for _ in range(n):
        perm = torch.randperm(len(x), generator=g)
        d = x[perm[: len(x) // 2]].mean(0) - x[perm[len(x) // 2:]].mean(0)
        out.append(d / d.norm())
    return torch.stack(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=600, help="situations (half after their D, half after their C)")
    parser.add_argument("--alphas", type=float, nargs="+", default=[-2, -1, -0.5, 0, 0.5, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--controls", type=int, default=0,
                        help="only steer: the signal vs this many random and this many data-like directions, then stop")
    parser.add_argument("--layers", type=int, nargs="+", help="layers to steer (default: best, 1/3, 1/2, 2/3)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pool = [s for s in situations(load_matches(args.run_dir)) if s["mine"]]
    after_d = [s for s in pool if s["theirs"].endswith("D")]
    after_c = [s for s in pool if s["theirs"].endswith("C")]
    k = min(args.n // 2, len(after_d), len(after_c))
    sits = rng.sample(after_d, k) + rng.sample(after_c, k)
    rng.shuffle(sits)
    is_d = torch.tensor([s["theirs"].endswith("D") for s in sits])
    half = len(sits) // 2
    model, tok = load(args.model)

    m, h = margins(model, tok, sits, hidden=True)  # h: (n, layers + 1, width)
    n_layers = h.shape[1]
    out = {"model": args.model, "situations": len(sits), "after_their_D": int(is_d.sum()),
           "p_coop": float(torch.sigmoid(m).mean()),
           "p_coop_after_D": float(torch.sigmoid(m[is_d]).mean()), "p_coop_after_C": float(torch.sigmoid(m[~is_d]).mean())}
    out["probe_r2"] = [ridge_r2(h[:half, i], m[:half], h[half:, i], m[half:]) for i in range(n_layers)]
    # baseline: how much of the margin the opponent's last move alone explains
    last = is_d.float().unsqueeze(1)
    out["probe_r2_last_move_only"] = ridge_r2(last[:half], m[:half], last[half:], m[half:], lam=1e-3)
    # "they just defected" direction from the first half; hidden_states[i + 1] is block i's output
    directions = [h[:half][is_d[:half], i].mean(0) - h[:half][~is_d[:half], i].mean(0) for i in range(n_layers)]
    norms = h[:half].norm(dim=-1).mean(0)
    best = max(range(1, n_layers), key=lambda i: out["probe_r2"][i])
    print(f"probe R^2 by layer {[round(r, 2) for r in out['probe_r2']]}; best {best}", file=sys.stderr)

    test = sits[half:]
    layers = args.layers or sorted({best, n_layers // 3, n_layers // 2, 2 * n_layers // 3})
    if args.controls:  # is the effect specific to the signal, or does any push this hard do it?
        g = torch.Generator().manual_seed(args.seed)
        out["controls"] = {}
        for layer in layers:
            rand = torch.randn(args.controls, h.shape[2], generator=g)
            kinds = {"signal": directions[layer].unsqueeze(0), "random": rand, "split_null": split_nulls(h[:half, layer], args.controls, g)}
            rows = out["controls"][layer] = {}
            for alpha in args.alphas:
                rows[str(alpha)] = {}
                for kind, vectors in kinds.items():
                    ps = []
                    for v in vectors:
                        with Steer(model, layer - 1, alpha * norms[layer] * v / v.norm()):
                            ps.append(float(torch.sigmoid(margins(model, tok, test)).mean()))
                    rows[str(alpha)][kind] = ps
                print(f"control layer {layer} alpha {alpha}: " + ", ".join(f"{k} {[round(p, 2) for p in v]}" for k, v in rows[str(alpha)].items()), file=sys.stderr)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))
        return 0
    out["steering"] = {}
    for layer in layers:
        unit = directions[layer] / directions[layer].norm()
        curve, masses = [], []
        for alpha in args.alphas:  # alpha in units of the layer's mean hidden-state norm
            mass = []
            with Steer(model, layer - 1, alpha * norms[layer] * unit):
                curve.append(float(torch.sigmoid(margins(model, tok, test, mass=mass)).mean()))
            masses.append(sum(mass) / len(mass))  # < ~0.9 means the model is broken, not steered
        out["steering"][layer] = {str(a): {"p_coop": c, "mass_on_choices": w} for a, c, w in zip(args.alphas, curve, masses)}
        print(f"steer block output {layer}: P(coop) {[round(c, 3) for c in curve]} mass {[round(w, 3) for w in masses]}", file=sys.stderr)

    with Quantized(model, mixed_plan(model, [])):
        m4, h4 = margins(model, tok, test, hidden=True)
    err = h4 - h[half:]
    along = []
    g = torch.Generator().manual_seed(args.seed)
    first = h[:half]
    for i in range(1, n_layers):
        unit = directions[i] / directions[i].norm()
        rand = torch.randn(32, unit.numel(), generator=g)
        rand = rand / rand.norm(dim=1, keepdim=True)
        nulls = split_nulls(first[:, i], 32, g)
        along.append({"layer": i, "error_along_direction": float((err[:, i] @ unit).abs().mean()),
                      "error_along_random": float((err[:, i] @ rand.T).abs().mean()),
                      "error_along_split_null": float((err[:, i] @ nulls.T).abs().mean()),
                      "error_norm": float(err[:, i].norm(dim=-1).mean())})
    out["int4_error"] = along
    out["int4_margin_change"] = float((m4 - m[half:]).abs().mean())
    out["int4_p_coop_after_D"] = [float(torch.sigmoid(m[half:][is_d[half:]]).mean()),
                                  float(torch.sigmoid(m4[is_d[half:]]).mean())]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("int4_error", "probe_r2")}, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
