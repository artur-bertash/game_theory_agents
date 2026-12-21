"""Weight quantization simulated in place ("fake quant"), for studying what 4-bit does to decisions.

Each linear layer's weights are rounded to `bits` bits in groups of 128 inputs,
with a scale and zero point per group (the asymmetric round-to-nearest scheme
behind common 4-bit formats such as AWQ's), then stored back in the model's
dtype. The numbers the model computes with are then exactly the 4-bit values, so
decisions match a real 4-bit kernel up to arithmetic order.

Decision-safe 4-bit: rank layers by how much quantizing that layer alone moves
the decision margin logit(A) - logit(B) on calibration situations, and keep the
most sensitive ones at 8 bits within a bit budget.
"""

import torch

GROUP = 128


def quantize_weight(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """Round-to-nearest, asymmetric, per group of `group` input columns. Returns a new tensor."""
    out_features, in_features = w.shape
    g = w.float().reshape(out_features, in_features // group, group)
    lo, hi = g.amin(dim=-1, keepdim=True), g.amax(dim=-1, keepdim=True)
    levels = 2**bits - 1
    scale = (hi - lo).clamp(min=1e-8) / levels
    zero = torch.round(-lo / scale)
    q = torch.clamp(torch.round(g / scale) + zero, 0, levels)
    return ((q - zero) * scale).reshape(out_features, in_features).to(w.dtype)


def linear_layers(model) -> dict[str, torch.nn.Linear]:
    """Every linear layer in the transformer blocks (not the embeddings or the output head)."""
    return {name: mod for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear) and "layers." in name}


class Quantized:
    """Context manager: quantize the named layers (name -> bits), restore the original weights on exit."""

    def __init__(self, model, plan: dict[str, int]):
        self.layers, self.plan, self.saved = linear_layers(model), plan, {}

    def __enter__(self):
        for name, bits in self.plan.items():
            w = self.layers[name].weight
            self.saved[name] = w.data.to("cpu", copy=True)  # two copies of an 8B model do not fit on a 24 GB GPU
            w.data = quantize_weight(w.data, bits)
        return self

    def __exit__(self, *exc):
        for name, w in self.saved.items():
            self.layers[name].weight.data = w.to(self.layers[name].weight.device)
        self.saved = {}


def average_bits(model, plan: dict[str, int], default: int = 16) -> float:
    """Weight-count-weighted average bits over the transformer-block linear layers."""
    layers = linear_layers(model)
    total = sum(m.weight.numel() for m in layers.values())
    return sum(m.weight.numel() * plan.get(n, default) for n, m in layers.items()) / total


def mixed_plan(model, keep_8bit: list[str]) -> dict[str, int]:
    """4 bits everywhere except the listed layers, which get 8."""
    return {n: 8 if n in keep_8bit else 4 for n in linear_layers(model)}


AWQ_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)  # AWQ "gemm" layout: output column k of 8 sits in nibble ORDER[k]


def awq_unpack(q: torch.Tensor) -> torch.Tensor:
    """int32 (rows, cols) -> 4-bit values (rows, cols * 8)."""
    wide = q.to(torch.int64) & 0xFFFFFFFF
    return torch.stack([(wide >> (4 * k)) & 15 for k in AWQ_ORDER], dim=-1).reshape(q.shape[0], -1)


def awq_dequantize(qweight, qzeros, scales, group: int = GROUP) -> torch.Tensor:
    """AWQ tensors -> a Linear weight (outputs, inputs). qweight is (inputs, outputs / 8), one scale per input group."""
    w, z = awq_unpack(qweight).float(), awq_unpack(qzeros).float()
    z, s = (t.repeat_interleave(group, dim=0) for t in (z, scales.float()))
    return ((w - z) * s).T
