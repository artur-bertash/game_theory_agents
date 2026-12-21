"""Simulated quantization: right number of levels, bounded error, weights restored."""

import pytest

torch = pytest.importorskip("torch")

from game_theory_agents.quant import (  # noqa: E402
    Quantized,
    average_bits,
    mixed_plan,
    quantize_weight,
)


def test_four_bits_means_at_most_16_values_per_group_and_half_a_step_of_error():
    w = torch.randn(8, 256)
    q = quantize_weight(w, 4)
    for row in range(8):
        for g in range(2):
            orig, quant = w[row, g * 128:(g + 1) * 128], q[row, g * 128:(g + 1) * 128]
            assert quant.unique().numel() <= 16
            step = (orig.max() - orig.min()) / 15
            assert (orig - quant).abs().max() <= step / 2 + step * 0.51  # rounding plus the zero-point shift
    assert (quantize_weight(w, 8) - w).abs().max() < (q - w).abs().max() / 8


def test_context_restores_weights_and_counts_bits():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(256, 4, bias=False), torch.nn.Linear(128, 4, bias=False)])
    before = [m.weight.clone() for m in model.layers]
    plan = mixed_plan(model, keep_8bit=["layers.0"])
    assert plan == {"layers.0": 8, "layers.1": 4}
    assert average_bits(model, plan) == pytest.approx((1024 * 8 + 512 * 4) / 1536)
    with Quantized(model, plan):
        assert not torch.equal(model.layers[1].weight, before[1])
    assert all(torch.equal(m.weight, b) for m, b in zip(model.layers, before))
