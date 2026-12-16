"""Is the decision shift in the AWQ weights themselves, or in how the server runs them?

Unpacks an AWQ checkpoint into ordinary 16-bit weights, loads them into the original model and reads
P(cooperate) with plain PyTorch, next to what vLLM reported for the same situations (from scripts/leans.py):
    uv run --group research python scripts/awq_check.py --model Qwen/Qwen3-8B --awq Qwen/Qwen3-8B-AWQ \
        --leans results/gpu/quant/leans --out results/gpu/inside/awq.json
If PyTorch with the AWQ weights agrees with vLLM's AWQ, the weights are the cause; if it agrees with bf16, the server is.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

from game_theory_agents.inside import load, margins
from game_theory_agents.llm_entry import read_jsonl
from game_theory_agents.quant import Quantized, linear_layers, mixed_plan

ORDER = (0, 4, 1, 5, 2, 6, 3, 7)  # AWQ "gemm" layout: output column k of 8 sits in nibble ORDER[k]


def unpack(q: torch.Tensor) -> torch.Tensor:
    """int32 (rows, cols) -> 4-bit values (rows, cols * 8)."""
    wide = q.to(torch.int64) & 0xFFFFFFFF
    return torch.stack([(wide >> (4 * k)) & 15 for k in ORDER], dim=-1).reshape(q.shape[0], -1)


def dequantize(qweight, qzeros, scales, group: int = 128) -> torch.Tensor:
    """AWQ tensors -> a Linear weight (outputs, inputs). qweight is (inputs, outputs / 8), one scale per input group."""
    w, z = unpack(qweight).float(), unpack(qzeros).float()
    z, s = (t.repeat_interleave(group, dim=0) for t in (z, scales.float()))
    return ((w - z) * s).T


def load_awq(model, name: str) -> float:
    """Replace the model's weights by the AWQ checkpoint's. Returns the lowest correlation with the originals."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    files = sorted(Path(snapshot_download(name)).glob("*.safetensors"))
    where = {}
    for f in files:
        with safe_open(f, "pt") as h:
            where.update({k: f for k in h.keys()})

    def get(key):
        with safe_open(where[key], "pt") as h:
            return h.get_tensor(key)

    layers, worst = linear_layers(model), 1.0
    assert {k.removesuffix(".qweight") for k in where if k.endswith(".qweight")} == set(layers)
    for key, layer in layers.items():
        w = dequantize(*(get(f"{key}.{part}").to(layer.weight.device) for part in ("qweight", "qzeros", "scales")))
        # AWQ rescales input columns, so compare column by column; a wrong unpacking order would give ~0
        a, b = layer.weight.float(), w
        worst = min(worst, float(torch.nn.functional.cosine_similarity(a, b, dim=0).median()))
        layer.weight.data = w.to(layer.weight.dtype)
    copied = 0
    for pname, p in model.named_parameters():
        if pname in where:  # norms and embeddings (AWQ folds its rescaling into the norms)
            p.data = get(pname).to(p.device, p.dtype)
            copied += 1
    print(f"replaced {len(layers)} linear layers (lowest median column cosine {worst:.3f}) and {copied} other tensors", file=sys.stderr)
    return worst


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--awq", required=True)
    parser.add_argument("--leans", type=Path, required=True, help="folder with vLLM's bf16.jsonl and int4.jsonl")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    vllm = {f: {(r["mine"], r["theirs"]): r["p_coop"] for r in read_jsonl(args.leans / f"{f}.jsonl")} for f in ("bf16", "int4")}
    keys = random.Random(0).sample([k for k in vllm["bf16"] if k in vllm["int4"]], args.n)
    sits = [{"mine": a, "theirs": b} for a, b in keys]
    p = {f"vllm {f}": torch.tensor([vllm[f][k] for k in keys]) for f in vllm}
    model, tok = load(args.model)

    def read():
        return torch.sigmoid(margins(model, tok, sits)).float()

    p["torch bf16"] = read()
    with Quantized(model, mixed_plan(model, [])):
        p["torch plain 4-bit"] = read()
    worst = load_awq(model, args.awq)
    p["torch awq weights"] = read()
    out = {"situations": args.n, "lowest_median_column_cosine": worst, "p_coop": {k: float(v.mean()) for k, v in p.items()},
           "mean_abs_diff": {f"{a} vs {b}": float((p[a] - p[b]).abs().mean()) for a in p for b in p if a < b},
           "flips": {f"{a} vs {b}": float(((p[a] >= 0.5) != (p[b] >= 0.5)).float().mean()) for a in p for b in p if a < b}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
