import pytest

torch = pytest.importorskip("torch")


def test_awq_unpack_round_trip():
    import sys
    sys.path.insert(0, "scripts")
    from awq_check import ORDER, dequantize

    def pack(v):  # (rows, outputs) of 0..15 -> int32 (rows, outputs / 8)
        v = v.reshape(v.shape[0], -1, 8).to(torch.int64)
        total = sum(v[..., i] << (4 * k) for i, k in enumerate(ORDER))
        return torch.where(total >= 2**31, total - 2**32, total).to(torch.int32)

    g = torch.Generator().manual_seed(0)
    w, z = torch.randint(0, 16, (256, 16), generator=g), torch.randint(0, 16, (2, 16), generator=g)
    s = torch.rand(2, 16, generator=g)
    want = (w - z.repeat_interleave(128, 0)) * s.repeat_interleave(128, 0)
    assert torch.allclose(dequantize(pack(w), pack(z), s), want.T.float())
