import pytest

torch = pytest.importorskip("torch")

from game_theory_agents.w4_kernel import dequantize, pack, w4_matmul  # noqa: E402


def test_pack_round_trip_matches_rounding():
    from game_theory_agents.quant import quantize_weight

    w = torch.randn(256, 64)
    qw, s, z = pack(w)
    # quant.py rounds rows of (out, in) per input group; here W is (in, out), so transpose
    want = quantize_weight(w.T.contiguous(), 4).T
    assert torch.allclose(dequantize(qw, s, z).float(), want, atol=2e-3 * w.abs().max())


@pytest.mark.skipif(w4_matmul is None or not torch.cuda.is_available(), reason="needs Triton and a CUDA GPU")
@pytest.mark.parametrize("m", [1, 7, 64, 300])
def test_kernel_matches_reference(m):
    w = torch.randn(512, 384, device="cuda", dtype=torch.float16) * 0.02
    qw, s, z = pack(w)
    x = torch.randn(m, 512, device="cuda", dtype=torch.float16)
    ref = (x.float() @ dequantize(qw, s, z).float())
    got = w4_matmul(x, qw, s, z).float()
    assert (got - ref).abs().max() <= 1e-2 * ref.abs().max()
