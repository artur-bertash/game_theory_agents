"""A 4-bit-weight matrix multiply in Triton: y = x @ dequant(W), with W stored as packed 4-bit integers.

The weights never exist in 16 bits in GPU memory: each tile is unpacked and rescaled in registers right
before the multiply, so the kernel reads 4x fewer weight bytes than a 16-bit matmul. That matters when
the GPU waits on memory (small batches, i.e. decoding); with big batches it waits on arithmetic instead.

Layout (asymmetric, per group of `group` input rows, the scheme of src/game_theory_agents/quant.py):
    qweight (K // 8, N) int32: input row k sits in nibble k % 8 of row k // 8
    scales, zeros (K // group, N) float16:  W[k, n] = (q[k, n] - zeros[k // group, n]) * scales[k // group, n]
"""

import torch

from game_theory_agents.quant import GROUP


def pack(w: torch.Tensor, group: int = GROUP):
    """Quantize a (K, N) weight to 4 bits per group of input rows. Returns qweight, scales, zeros."""
    k, n = w.shape
    g = w.float().reshape(k // group, group, n)
    lo, hi = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
    scale = (hi - lo).clamp(min=1e-8) / 15
    zero = torch.round(-lo / scale)
    q = torch.clamp(torch.round(g / scale) + zero, 0, 15).to(torch.int64).reshape(k // 8, 8, n)
    packed = sum(q[:, i] << (4 * i) for i in range(8))
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed, scale.squeeze(1).half(), zero.squeeze(1).half()


def dequantize(qweight, scales, zeros, group: int = GROUP) -> torch.Tensor:
    """The (K, N) float16 weight the kernel multiplies by (reference for tests and the PyTorch baseline)."""
    wide = qweight.to(torch.int64) & 0xFFFFFFFF
    q = torch.stack([(wide >> (4 * i)) & 15 for i in range(8)], dim=1).reshape(-1, qweight.shape[1])
    return ((q.half() - zeros.repeat_interleave(group, 0)) * scales.repeat_interleave(group, 0)).half()


try:
    import triton
    import triton.language as tl

    # Small batches are limited by memory reads, and an (M, N) grid alone launches too few blocks to keep
    # every memory channel busy (N=4096 with BN=64 is 64 blocks on a 58-SM L4). Split-K also cuts the
    # K loop into SPLIT_K parts run in parallel, each adding its partial sum into a float32 output.
    def _configs():
        out = []
        # BK <= GROUP and divides it, so one tile of K rows shares a single row of scales and zeros
        for bm, bn, bk, w, st, sk in [(16, 32, 128, 4, 4, 1), (16, 64, 128, 4, 4, 1), (16, 128, 128, 4, 3, 1),
                                      (16, 64, 128, 4, 4, 2), (16, 64, 128, 4, 4, 4), (16, 32, 128, 4, 4, 4),
                                      (16, 128, 64, 4, 4, 2), (32, 64, 128, 4, 4, 2), (64, 64, 64, 4, 3, 1),
                                      (64, 128, 64, 8, 3, 1), (128, 128, 32, 8, 3, 1), (128, 64, 64, 4, 3, 1),
                                      (128, 256, 64, 8, 3, 1), (128, 128, 64, 8, 3, 1)]:
            out.append(triton.Config({"BM": bm, "BN": bn, "BK": bk, "SPLIT_K": sk}, num_warps=w, num_stages=st))
        return out

    @triton.autotune(configs=_configs(), key=["M", "N", "K"], reset_to_zero=["y_ptr"])
    @triton.jit
    def _w4_matmul(x_ptr, q_ptr, s_ptr, z_ptr, y_ptr, M, N, K,
                   sxm, sxk, sqk, sqn, ssg, ssn, sym, syn,
                   GROUP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr):
        pid_m, pid_n, pid_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        shifts = tl.arange(0, 8) * 4
        for k0 in range(pid_k * BK, K, BK * SPLIT_K):
            rk = k0 + tl.arange(0, BK)
            x = tl.load(x_ptr + rm[:, None] * sxm + rk[None, :] * sxk, mask=rm[:, None] < M, other=0.0)
            # each packed int32 is read once, as a (BK // 8, BN) tile, and unpacked in registers:
            # row 8i + j of the tile is nibble j of packed row i
            rp = k0 // 8 + tl.arange(0, BK // 8)
            packed = tl.load(q_ptr + rp[:, None] * sqk + rn[None, :] * sqn, mask=rn[None, :] < N, other=0)
            q = tl.reshape((packed[:, None, :] >> shifts[None, :, None]) & 0xF, (BK, BN))
            g = k0 // GROUP
            s = tl.load(s_ptr + g * ssg + rn * ssn, mask=rn < N, other=0.0)
            z = tl.load(z_ptr + g * ssg + rn * ssn, mask=rn < N, other=0.0)
            w = (q.to(tl.float16) * s[None, :] - (z * s)[None, :]).to(tl.float16)
            acc += tl.dot(x, w)
        ptrs = y_ptr + rm[:, None] * sym + rn[None, :] * syn
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        if SPLIT_K == 1:
            tl.store(ptrs, acc, mask=mask)
        else:
            tl.atomic_add(ptrs, acc, mask=mask, sem="relaxed")

    def w4_matmul(x: torch.Tensor, qweight, scales, zeros, group: int = GROUP) -> torch.Tensor:
        """x (M, K) float16 @ dequant(qweight) -> (M, N) float16."""
        m, k = x.shape
        n = qweight.shape[1]
        assert k % group == 0 and qweight.shape[0] * 8 == k and group % 128 == 0
        y = torch.zeros((m, n), device=x.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(m, meta["BM"]), triton.cdiv(n, meta["BN"]), meta["SPLIT_K"])  # noqa: E731
        _w4_matmul[grid](x, qweight, scales, zeros, y, m, n, k, *x.stride(), *qweight.stride(),
                         *scales.stride(), *y.stride(), GROUP=group)
        return y.half()

    def best_config(m: int, n: int, k: int) -> str:
        """The autotuned tile choice for a shape (after a call with that shape)."""
        hits = [c for key, c in _w4_matmul.cache.items() if tuple(key[:3]) == (m, n, k)]
        return str(hits[0]) if hits else ""
except ImportError:  # no Triton (e.g. macOS): pack/dequantize still work
    w4_matmul = None
