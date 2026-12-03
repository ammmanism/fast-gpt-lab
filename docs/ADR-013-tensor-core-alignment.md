# ADR-013: Tensor Core Dimensionality Alignment

**Status**: Accepted  
**Date**: 2026-04-21  
**Deciders**: Core Team

---

## Context

GPT-2's vocabulary size, 50,257, is not a multiple of 8, which can push cuBLAS off its fastest tensor-core kernels for the final LM-head matrix multiplication (`hidden_dim -> vocab_size`).

## Decision

We introduce a `pad_vocab_size` utility in `src/vanilla/tensor_cores.py`. If the tokenizer yields an unaligned dimension, we physically pad the embedding matrix and the final linear layer weight matrix to the nearest multiple of `8` (e.g., `50,264`). The extra logit indices are never supervised during CrossEntropy.

## Consequences
- ✅ Keeps the final matmul on tensor-core-friendly dimensions (the default config uses vocab 50304 — 50,257 rounded to a multiple of 64; `pad_vocab_size` in `src/vanilla/tensor_cores.py` is the utility).
- ✅ Any end-to-end throughput effect is hardware-dependent and not claimed as measured.
- ❌ Wastes a microscopic fraction of VRAM for parameters that are mathematically ignored.
