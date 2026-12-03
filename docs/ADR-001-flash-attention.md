# ADR-001: Use FlashAttention over Vanilla Attention

**Status**: Accepted  
**Date**: 2026-04-19  
**Deciders**: Core Team

---

## Context

Standard scaled dot-product attention materialises the full $N \times N$ attention matrix in GPU HBM (high-bandwidth memory). For $N=4096$ with 12 heads on A100:

$$\text{Memory} = 12 \times 4096^2 \times 2\text{B} = 402\text{MB}$$

This completely dominates GPU memory at long context lengths. Worse, it is **IO-bound** — the matrix is written to HBM and immediately read back, wasting bandwidth.

## Decision

We use `torch.nn.functional.scaled_dot_product_attention` (SDPA) as the default backend, which routes to PyTorch's FlashAttention / memory-efficient CUDA backends.

For maximum control and readability, a hand-written **Triton forward kernel** is available in `src/kernels/flash_attention.py` (no-grad / inference only). A fused backward is future work — `src/kernels/flash_attn_bwd.py` raises `NotImplementedError` rather than returning uninitialized memory.

## Consequences

**Positive:**
- Avoids HBM reads/writes of the $N \times N$ matrix (IO-complexity argument, Dao et al. 2022 — not a throughput claim measured in this repo)
- $O(N)$ memory → enables longer contexts without OOM
- No accuracy loss (mathematically equivalent to standard attention)

**Negative:**
- Triton dependency (Linux/CUDA only — Windows fallback to SDPA)
- Backward kernel is more complex to implement and debug
- Custom kernel requires Triton ≥ 2.1

## Alternatives Considered

| Option | Memory | Complexity |
|--------|--------|------------|
| Vanilla PyTorch | O(N²) | Low |
| xFormers memory-efficient | O(N) | Medium |
| **SDPA → FlashAttention (chosen)** | **O(N)** | **Low** |
| SAGE Attention | O(N) | High |

Speedups are hardware- and shape-dependent; this repo measures kernels empirically
(see [`benchmarks/results/`](../benchmarks/results/)) rather than citing them.

## References
- Dao et al. (2022) [FlashAttention](https://arxiv.org/abs/2205.14135)
- Dao et al. (2023) [FlashAttention-2](https://arxiv.org/abs/2307.08691)
