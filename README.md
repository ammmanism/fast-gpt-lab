<div align="center">

# ⚡ fast-gpt-lab

**A production-grade LLM research engine — built from first principles.**

[![Version](https://img.shields.io/badge/release-v1.1.0--alpha-0f172a?style=for-the-badge&labelColor=0f172a&color=6366f1)](https://github.com/ammmanism/fast-gpt-lab/releases)
[![License](https://img.shields.io/badge/license-MIT-0f172a?style=for-the-badge&labelColor=0f172a&color=f59e0b)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=for-the-badge&labelColor=0f172a)](https://python.org)

<br/>

> *Not a tutorial wrapper. Not a HuggingFace clone. A ground-up LLM engine engineered for researchers who want to understand and control every FLOP.*

<br/>

</div>

---

### TL;DR (7 lines)

1. **What it is**: Dependency-minimal PyTorch + Triton LLM engine implementing modernized GPT (SwiGLU, optional RoPE, Pre-Norm) and hand-written Triton kernels (SwiGLU, LayerNorm+Residual, RoPE).
2. **Training, measured on a free Colab T4**: 124M model at **2922.7 tok/s**, **3.36% MFU** (6N·tok/s ÷ 65 TFLOPS fp16 peak), **6.667 GB** peak VRAM — 10 steps, batch 8 × 512 tokens, bf16 autocast, torch 2.14.1+cu130 ([run JSON](benchmarks/results/colab_tesla_t4_20261203_110033.json) · [CSV](benchmarks/results/colab_tesla_t4_20261203_110033_train_decode.csv)). No trained weights or downstream scores are claimed.
3. **Kernel truth, same run**: fused Triton LN+Residual beats eager only above M≈4096 (0.095 vs 0.141 ms at M=4096; 0.153 vs 0.273 ms at M=8192); dual-GEMM Triton SwiGLU is slower than cuBLAS at every M (307.287 vs 18.878 ms at M=8192). `torch.compile` failed in this runtime (`t_compile_ms = inf`) — [kernel CSV](benchmarks/results/colab_tesla_t4_20261203_110033_kernels.csv).
4. **KV cache, same run**: cached decode **83.053 ms/token** vs **186.47 ms/token** without (**2.25× faster**), TTFT **127.05 ms** — [CSV](benchmarks/results/colab_tesla_t4_20261203_110033_train_decode.csv).
5. **10-minute single-file tour**: Run [`fast_gpt_minimal.py`](fast_gpt_minimal.py) to verify forward/backward numerical parity and time one training step; writes [`benchmarks/data/minimal_repro.csv`](benchmarks/data/minimal_repro.csv).
6. **No black boxes**: Every component—Byte-level BPE (`src/tokenizer/bpe.py`), Triton kernels (`src/kernels/`), MFU/trace profiler (`profiling/`), and zero-shot evals (`eval/hellaswag.py`, `eval/perplexity.py`)—is written from scratch in pure Python/Triton.
7. **Reproduce these numbers**: `python benchmarks/colab_bench.py --device cuda` on a Colab T4 writes the JSON + both CSVs into `benchmarks/results/` ([runner](benchmarks/colab_bench.py)).

---

### Architecture (diagrams in [`docs/architecture.md`](docs/architecture.md))

- **GPT core**: `src/vanilla/model.py` — SwiGLU, Pre-Norm, weight-tied LM head, optional RoPE
- **Attention & kernels**: `src/kernels/` — training routes to PyTorch SDPA (FlashAttention backend on CUDA); a standalone Triton FlashAttention **forward** exists for inference/no-grad (its backward raises `NotImplementedError`); fused SwiGLU, LayerNorm+Residual, and RoPE are wired into the model via `use_triton_kernels`
- **Training**: `src/vanilla/train.py` — AdamW decoupled WD, AMP, gradient accumulation, W&B
- **Distributed**: `training/` — FSDP/DDP via SLURM/MPI native bootstrap
- **Evaluation**: `eval/` — HellaSwag, WikiText-103 perplexity
- **Inference**: `deploy/` — FastAPI + SSE streaming, continuous batching, TUI
- **Profiling**: `profiling/` — MFU calculator, Chrome trace analyzer, memory auditor

---

### Quick Start

**Requirements**: Python 3.10+ (CI runs 3.12), `uv`. CPU-only works for everything except the Triton kernel paths (those need CUDA).

```bash
# 1. Clone and enter
git clone https://github.com/ammmanism/fast-gpt-lab && cd fast-gpt-lab

# 2. Bootstrap environment with uv
make setup
# = uv venv && uv sync

# 3. Train GPT-2 small (config-driven)
make train
# = uv run python -m src.vanilla.train --config configs/gpt2_small.yaml

# 4. Verify forward/backward parity + time one training step
make profile
# writes benchmarks/data/minimal_repro.csv

# 5. Throughput benchmark table
make bench

# 6. Serve the inference gateway
make serve
# FastAPI + SSE at http://localhost:8000

# 7. Interactive terminal chat (streams from the gateway)
make tui
```

**Makefile targets:**

| Target | What it actually runs |
|---|---|
| `make setup` | `uv venv` + `uv sync` — environment bootstrap |
| `make train` | `src.vanilla.train --config configs/gpt2_small.yaml` |
| `make bench` | `benchmarks/run_bench.py` — prints a throughput table |
| `make profile` | `fast_gpt_minimal.py` — parity + one-step timing → `benchmarks/data/minimal_repro.csv` |
| `make serve` | `uvicorn deploy.api:app` — FastAPI + SSE gateway |
| `make tui` | `deploy/tui.py` — rich terminal chat |
| `make test` | `uv run pytest eval/` |
| `make check` | `uv run ruff check .` — the CI lint gate |
| `make typecheck` | `uv run mypy src` — informational: currently failing, not CI-enforced |
| `make clean` | remove caches |

**Model size presets** (`src/vanilla/config.py` — classmethods):

```python
GPTConfig.micro()       # 2L/2H/64D, ctx 64 — CPU smoke test (what CI runs)
GPTConfig.gpt2_small()  # 12L/12H/768D — 124M params (124.37M measured in the T4 run)
GPTConfig.gpt2_medium() # 24L/16H/1024D — plus .gpt2_large() / .gpt2_xl() beyond
```

---

### Engineering Whitepaper — Architectural Decision Records

> 14 ADRs live in [`docs/`](docs/) (`ADR-001`–`ADR-015`, with an `ADR-004` numbering gap). Three of them are summarized below and linked to their docs; two smaller decisions (fused LN+residual, weight tying) are recorded inline only.

### ADR-002 · SwiGLU over GELU ([docs](docs/ADR-002-swiglu.md))

**Decision**: Replace standard GELU activation with SwiGLU (`FFN(x) = (xW₁ ⊙ σ(xV)) W₂`).

**Rationale**:
- PaLM, LLaMA-2/3, Mistral all converge on SwiGLU; Shazeer (2020, "GLU Variants Improve Transformer") reports quality gains at matched parameter count.
- Gating mechanism creates implicit feature selection; no extra parameters needed vs standard FFN.
- Fused Triton kernel eliminates two separate memory round-trips (gate + activation no longer split across ops).

**Trade-off**: FFN hidden dim must be adjusted (`4d × 2/3`) to match GELU parameter count. Handled in `config.py`.

---

### ADR-001 · SDPA for training; Triton FlashAttention forward as a readable reference ([docs](docs/ADR-001-flash-attention.md))

**Decision**: Training attention routes through `F.scaled_dot_product_attention` (`is_causal=True`), which dispatches to PyTorch's FlashAttention / memory-efficient CUDA backends. A hand-written Triton FlashAttention **forward** (`src/kernels/flash_attention.py`, online softmax, O(N) memory) exists as a standalone no-grad path; its backward is deliberately **not** implemented — `src/kernels/flash_attn_bwd.py` raises `NotImplementedError` rather than returning uninitialized memory.

**Rationale**:
- SDPA gives correct gradients with zero kernel-maintenance cost.
- The Triton forward keeps attention non-black-box in this repo: tiling, online softmax, and the log-sum-exp normalisation are all readable Triton.
- A fake backward would silently corrupt training; failing loudly is the honest failure mode.

**Trade-off**: The Triton forward is not dispatched by `GPT.forward` (the `use_flash_attn` config flag is currently unused) — call `flash_attention()` explicitly for the no-grad path. A fused backward is future work.

---

### ADR-010 · Multi-node bootstrap via SLURM/MPI env detection ([docs](docs/ADR-010-multi-node.md))

**Decision**: `cluster_orchestrator.py` reads `SLURM_*` and `OMPI_*` env vars directly for rank/world_size bootstrap.

**Rationale**:
- `torchrun` introduces a rendezvous daemon — a single point of failure at 100+ node scale.
- Direct SLURM integration allows scheduler-native fault recovery (job step restart vs full job restart).
- Removes the `torchrun` TCP-store rendezvous from the critical path.

**Trade-off**: Requires explicit `srun` invocation in SLURM scripts.

---

### Inline decision · Fused LayerNorm + Residual Add

**Decision**: Single Triton kernel combining `y = LayerNorm(x) + residual` rather than two sequential ops.

**Rationale**:
- Standard PyTorch: 2 memory reads (x, residual), 2 memory writes, 2 kernel launches, 2 SM occupancy windows.
- Fused kernel: 1 read of input, 1 write of output, 1 kernel launch — halves memory bandwidth for this op.
- In a 12-layer model this op fires 24× per forward pass. Whether fusion wins is shape-dependent: on the T4 run it beat eager only above M≈4096 ([kernel CSV](benchmarks/results/colab_tesla_t4_20261203_110033_kernels.csv)).

**Trade-off**: Harder to profile individually. Chrome trace instrumentation (`chrome_trace_analyzer.py`) compensates.

---

### Inline decision · Weight-Tied LM Head

**Decision**: LM head shares weight matrix with token embedding layer.

**Rationale**:
- Saves `vocab_size × d_model` parameters (≈25M params for vocab=50k, d=512) — pure memory reduction.
- Press & Wolf (2016) show no performance degradation; widely adopted in GPT-2, LLaMA, etc.
- Reduces checkpoint size proportionally, benefiting atomic checkpoint writes.

**Trade-off**: Gradient flows through embedding from two sources. Handled correctly by PyTorch autograd — no action needed.

---

*The remaining decisions are documented in [`docs/`](docs/): ADR-006 KV cache · ADR-007 quantization · ADR-008 telemetry · ADR-009 streaming datasets · ADR-011 MFU tracking · ADR-012 trace visualization · ADR-013 tensor-core alignment · ADR-014 benchmarking standards · ADR-015 FastAPI streaming.*

---

### Theoretical Foundations

Key mathematical results underpinning the implementation:

**Attention Memory Complexity** ([`src/kernels/flash_attention.py`](src/kernels/flash_attention.py)):
Standard attention materializes the full `n × n` attention matrix — `O(n²)` memory. The Triton forward computes attention in tiles with online softmax, never materializing the full matrix — an `O(n)` HBM footprint, numerically equivalent up to floating-point rounding.

**MFU Normalization** (`profiling/flop_calculator.py`):
Following Hoffmann et al. (Chinchilla), MFU is computed as:
```
MFU = (6 × N × tokens_per_second) / peak_hardware_TFLOPS
```
where `6N` accounts for both forward and backward pass FLOPs. This provides a hardware-agnostic efficiency metric comparable across GPU generations.

**BPE Compression** ([`src/tokenizer/bpe.py`](src/tokenizer/bpe.py)):
Byte-level BPE trained from scratch — GPT-2 regex pre-tokenisation, then iterative most-frequent-pair merges (`O(N·V)` for N = corpus size, V = vocab size, per the module docstring); `encode` applies learned merges in priority order with a per-chunk cache.

---

### Reproducibility

Training is config-driven — the YAML is the single source of run parameters (batch, LR schedule, `wandb` on/off):

```bash
make train   # = uv run python -m src.vanilla.train --config configs/gpt2_small.yaml
```

Deterministic rank-based data sharding lives in `src/vanilla/data_sharder.py`; checkpoint utilities in `training/checkpoint.py`.

CI enforces ([CI](.github/workflows/ci.yml) · [Performance Regression Check](.github/workflows/bench.yml)): `ruff check .` and the `eval/` test suite (including kernel-parity tests) on every push/PR, plus a CPU smoke of the model forward pass and the BPE roundtrip. No MFU regression gate or `mypy` runs today.

---

### Citation

```bibtex
@software{fast-gpt-lab,
  title   = {fast-gpt-lab: A Production-Grade LLM Research Engine},
  url     = {https://github.com/ammmanism/fast-gpt-lab},
  note    = {MIT licensed}
}
```

---

### License

MIT — see [LICENSE](LICENSE). Use it, fork it, ship it.

---

<div align="center">

**Built with engineering discipline. Documented with mathematical rigor. Optimized for hardware truth.**

*If this project helped your research or saved you GPU hours, leave a ⭐*

</div>