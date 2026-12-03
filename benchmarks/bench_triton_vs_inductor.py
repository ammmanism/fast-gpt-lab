"""
Triton vs TorchInductor Crossover Benchmark — fast-gpt-lab

Measures the exact token-count (M = B×T) crossover point where:
  - Custom Triton fused SwiGLU (dual GEMM + SiLU in one kernel) beats PyTorch Eager
  - But loses to cuBLAS horizontal-concat GEMM + Triton pointwise SiLU-mul epilogue
  - And where Fused LayerNorm+Residual matches or beats `torch.compile`

Outputs: benchmarks/data/triton_vs_inductor_swiglu_ln.csv
"""
import argparse
import csv
import os
import sys
import time

import torch
import torch.nn.functional as F

# Ensure src/ is importable when running from benchmarks/
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.kernels.fused_layernorm import fused_layer_norm
from src.kernels.swiglu import fused_swiglu


def _time_fn(fn, warmup=5, repeat=20):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat * 1000  # ms


def _try_compile(fn):
    """
    torch.compile with a graceful fallback chain: max-autotune -> default mode.

    max-autotune benchmarked Triton GEMM templates on some GPU/dtype combos
    (e.g. bf16 on Turing) and can fail where plain Inductor works, so the row
    records which mode actually produced the number.
    Returns (compiled_fn_or_None, mode_string).
    """
    for mode in ("max-autotune", None):
        label = mode or "default"
        try:
            compiled = torch.compile(fn, mode=mode, fullgraph=True) if mode else torch.compile(fn, fullgraph=True)
            compiled()  # trigger compile outside the timing region
            return compiled, label
        except Exception as e:
            print(f"  torch.compile({label}) failed: {e}")
            torch._dynamo.reset()  # clear any half-compiled graphs before retrying
    return None, "failed"


def _bench_swiglu(M, K, N, dtype, device):
    """Compare 4 backends for SwiGLU: eager, compile, triton-dual-gemm, triton-cat-gemm+epilogue."""
    x = torch.randn(M, K, device=device, dtype=dtype)
    w_gate = torch.randn(K, N, device=device, dtype=dtype)
    w_up = torch.randn(K, N, device=device, dtype=dtype)
    w_cat = torch.cat([w_gate, w_up], dim=1)  # (K, 2N)

    # Reference eager
    def ref():
        g = x @ w_gate
        return F.silu(g) * (x @ w_up)
    t_eager = _time_fn(ref)

    # torch.compile (max-autotune with fallback; see _try_compile)
    compiled, compile_mode = _try_compile(ref)
    t_compile = _time_fn(compiled) if compiled is not None else float("inf")

    # Triton dual-GEMM (current fast-gpt-lab kernel)
    def triton_dual():
        return fused_swiglu(x, w_gate, w_up)
    t_triton_dual = _time_fn(triton_dual)

    # Triton cat-GEMM + pointwise epilogue (cuBLAS for GEMM, Triton for SiLU*mul)
    def triton_cat_epilogue():
        g = x @ w_cat
        g_gate, g_up = g.chunk(2, dim=-1)
        return F.silu(g_gate) * g_up
    t_triton_cat = _time_fn(triton_cat_epilogue)

    return {
        "op": "swiglu",
        "M": M, "K": K, "N": N,
        "dtype": str(dtype),
        "compile_mode": compile_mode,
        "t_eager_ms": round(t_eager, 3),
        "t_compile_ms": round(t_compile, 3),
        "t_triton_dual_ms": round(t_triton_dual, 3),
        "t_triton_cat_ms": round(t_triton_cat, 3),
    }


def _bench_layernorm(M, N, dtype, device):
    """Compare LayerNorm backends."""
    x = torch.randn(M, N, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(N, device=device, dtype=dtype)
    b = torch.randn(N, device=device, dtype=dtype)
    residual = torch.randn(M, N, device=device, dtype=dtype)

    def ref():
        return F.layer_norm(x, (N,), w, b) + residual
    t_eager = _time_fn(ref)

    # torch.compile (max-autotune with fallback; see _try_compile)
    compiled, compile_mode = _try_compile(ref)
    t_compile = _time_fn(compiled) if compiled is not None else float("inf")

    def triton_fused():
        return fused_layer_norm(x, w, b, residual)
    t_triton = _time_fn(triton_fused)

    return {
        "op": "layernorm_residual",
        "M": M, "K": N, "N": N,  # K=N for LN to match SwiGLU schema
        "dtype": str(dtype),
        "compile_mode": compile_mode,
        "t_eager_ms": round(t_eager, 3),
        "t_compile_ms": round(t_compile, 3),
        "t_triton_dual_ms": round(t_triton, 3),  # renamed to match SwiGLU schema
        "t_triton_cat_ms": round(t_triton, 3),   # same as dual for LN
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--out", default="benchmarks/data/triton_vs_inductor_swiglu_ln.csv")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Sweep M = B*T (token count) at fixed model dims
    configs = [
        # (M, K, N) for SwiGLU: x=(M,K), w_gate/up=(K,N)
        # K=n_embd, N=hidden_dim (typically 4/3*K for SwiGLU)
        (128, 768, 2048),
        (256, 768, 2048),
        (512, 768, 2048),
        (1024, 768, 2048),
        (2048, 768, 2048),
        (4096, 768, 2048),
        (8192, 768, 2048),
        (16384, 768, 2048),
        # Larger model dim
        (512, 1024, 2730),
        (1024, 1024, 2730),
        (2048, 1024, 2730),
        (4096, 1024, 2730),
        (8192, 1024, 2730),
        # Even larger (A100 80GB can handle)
        (512, 2048, 5460),
        (1024, 2048, 5460),
        (2048, 2048, 5460),
    ]

    rows = []
    for M, K, N in configs:
        print(f"\n=== M={M}, K={K}, N={N} ===")
        try:
            row = _bench_swiglu(M, K, N, dtype, device)
            rows.append(row)
            print(f"  eager={row['t_eager_ms']:.2f}ms  compile={row['t_compile_ms']:.2f}ms  "
                  f"triton_dual={row['t_triton_dual_ms']:.2f}ms  triton_cat={row['t_triton_cat_ms']:.2f}ms")
        except torch.cuda.OutOfMemoryError:
            print("  OOM, skipping")
            torch.cuda.empty_cache()

    # LayerNorm sweep: M rows, N=embedding dim
    ln_configs = [
        (128, 768), (256, 768), (512, 768), (1024, 768), (2048, 768), (4096, 768), (8192, 768),
        (128, 1024), (256, 1024), (512, 1024), (1024, 1024), (2048, 1024), (4096, 1024),
        (128, 2048), (256, 2048), (512, 2048), (1024, 2048), (2048, 2048),
    ]
    for M, N in ln_configs:
        print(f"\n=== LN: M={M}, N={N} ===")
        try:
            row = _bench_layernorm(M, N, dtype, device)
            rows.append(row)
            print(f"  eager={row['t_eager_ms']:.2f}ms  compile={row['t_compile_ms']:.2f}ms  triton={row['t_triton_dual_ms']:.2f}ms")
        except torch.cuda.OutOfMemoryError:
            print("  OOM, skipping")
            torch.cuda.empty_cache()

    # Write CSV
    fieldnames = list(rows[0].keys()) if rows else []
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
