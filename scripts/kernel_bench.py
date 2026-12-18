"""Benchmark the Triton 4-bit matmul against PyTorch on Qwen3-8B's layer shapes, and check it is exact.

    uv run --group research python scripts/kernel_bench.py --out results/gpu/kernel/bench.json

For each shape and batch size M: cuBLAS float16 matmul (the 16-bit baseline), PyTorch dequantize-then-matmul
(the naive way to run 4-bit weights), and the Triton kernel. Also the bytes moved per call, so the speedups
can be read against the GPU's memory bandwidth.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import triton

from game_theory_agents.w4_kernel import best_config, dequantize, pack, w4_matmul

SHAPES = {"q/o_proj": (4096, 4096), "k/v_proj": (4096, 1024), "gate/up_proj": (4096, 12288), "down_proj": (12288, 4096)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024, 4096])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    out = {"gpu": torch.cuda.get_device_name(), "rows": []}
    # the memory roofline: the fastest a plain device-to-device copy streams bytes on this GPU
    buf = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    copy_ms = triton.testing.do_bench(lambda: buf.clone())
    out["copy_GBps"] = 2 * buf.numel() / copy_ms / 1e6
    print(f"copy bandwidth {out['copy_GBps']:.0f} GB/s", flush=True)
    for name, (k, n) in SHAPES.items():
        w = torch.randn(k, n, device="cuda", dtype=torch.float16) * 0.02
        qw, s, z = pack(w)
        wq = dequantize(qw, s, z)
        for m in args.batches:
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            ref = x @ wq
            got = w4_matmul(x, qw, s, z)
            err = float((got.float() - ref.float()).abs().max() / ref.float().abs().max())
            ms = {"cublas_fp16": triton.testing.do_bench(lambda: x @ w),
                  "torch_dequant_matmul": triton.testing.do_bench(lambda: x @ dequantize(qw, s, z)),
                  "triton_w4": triton.testing.do_bench(lambda: w4_matmul(x, qw, s, z))}
            bytes16 = 2 * (m * k + k * n + m * n)
            bytes4 = 2 * (m * k + m * n) + k * n // 2 + 4 * (k // 128) * n
            row = {"config": best_config(m, n, k), "layer": name, "K": k, "N": n, "M": m, "max_rel_err": err, "ms": ms,
                   "speedup_vs_cublas": ms["cublas_fp16"] / ms["triton_w4"],
                   "speedup_vs_dequant": ms["torch_dequant_matmul"] / ms["triton_w4"],
                   "GBps_cublas": bytes16 / ms["cublas_fp16"] / 1e6, "GBps_triton": bytes4 / ms["triton_w4"] / 1e6,
                   "TFLOPs_cublas": 2 * m * k * n / ms["cublas_fp16"] / 1e9, "TFLOPs_triton": 2 * m * k * n / ms["triton_w4"] / 1e9}
            out["rows"].append(row)
            print(f"{name:12} M={m:5}  cublas {ms['cublas_fp16']:.3f} ms  dequant {ms['torch_dequant_matmul']:.3f}  "
                  f"triton {ms['triton_w4']:.3f}  x{row['speedup_vs_cublas']:.2f} vs cublas  err {err:.1e}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
