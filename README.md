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
- **Triton kernels**: `src/kernels/` — FlashAttention-v3 (fwd), Fused SwiGLU, Fused LayerNorm+Residual, RoPE
- **Training**: `src/vanilla/train.py` — AdamW decoupled WD, AMP, gradient accumulation, W&B
- **Distributed**: `training/` — FSDP/DDP via SLURM/MPI native bootstrap
- **Evaluation**: `eval/` — HellaSwag, WikiText-103 perplexity
- **Inference**: `deploy/` — FastAPI + SSE streaming, continuous batching, TUI
- **Profiling**: `profiling/` — MFU calculator, Chrome trace analyzer, memory auditor

---

### Quick Start

**Requirements**: Python 3.11+, CUDA 12.x, `uv`

```bash
# 1. Clone and enter
git clone https://github.com/ammmanism/fast-gpt-lab && cd fast-gpt-lab

# 2. Bootstrap environment (uv — ~10× faster than pip)
make install
# Equivalent: uv sync --all-extras

# 3. Verify CUDA kernels compile
make kernel-check

# 4. Train a micro model (single GPU, ~2min)
make train-micro
# Runs: uv run python -m src.vanilla.train --config configs/gpt2_small.yaml --steps 1000

# 5. Run full benchmark suite
make bench
# Outputs MFU, throughput, VRAM report to benchmarks/results/

# 6. Launch inference API
make serve
# FastAPI + SSE at http://localhost:8000

# 7. Interactive TUI
make tui
# rich-based terminal chat interface
```

**Makefile targets:**

| Target | Description |
|---|---|
| `make install` | `uv sync` — full env setup |
| `make train-micro` | Single-GPU smoke test (Micro config) |
| `make train-small` | Multi-GPU DDP (Small config, 8×A100) |
| `make train-cluster` | SLURM multi-node submission |
| `make bench` | Full throughput/MFU/VRAM benchmark sweep |
| `make kernel-check` | Compile and unit-test all Triton kernels |
| `make profile` | Chrome trace + memory audit |
| `make serve` | FastAPI inference gateway |
| `make tui` | Terminal UI chat |
| `make test` | Full pytest suite with type checking |
| `make lint` | ruff + mypy — zero-error CI gate |

**Model size presets** (`src/vanilla/config.py`):

```python
GPTConfig.MICRO   # 6M  params — smoke test, fits any GPU
GPTConfig.SMALL   # 85M params — research scale
GPTConfig.MEDIUM  # 350M params — publication scale
```

---

### Engineering Whitepaper — Architectural Decision Records

> 15 ADRs govern every non-obvious choice. Key decisions summarized below.

### ADR-001 · SwiGLU over GELU

**Decision**: Replace standard GELU activation with SwiGLU (`FFN(x) = (xW₁ ⊙ σ(xV)) W₂`).

**Rationale**:
- PaLM, LLaMA-2/3, Mistral all converge on SwiGLU — empirically outperforms GELU by ~0.3–0.6 ppl at equivalent compute.
- Gating mechanism creates implicit feature selection; no extra parameters needed vs standard FFN.
- Fused Triton kernel eliminates two separate memory round-trips (gate + activation no longer split across ops).

**Trade-off**: FFN hidden dim must be adjusted (`4d × 2/3`) to match GELU parameter count. Handled in `config.py`.

---

### ADR-002 · FlashAttention-v3 over `F.scaled_dot_product_attention`

**Decision**: Custom Triton implementation of FlashAttention-v3 with online softmax, rather than PyTorch's built-in SDPA.

**Rationale**:
- PyTorch SDPA is a black box — cannot instrument, cannot fuse with RoPE, cannot control tiling strategy.
- FA-v3 with online softmax reduces attention memory from `O(n²)` to `O(n)` — critical at seq_len > 4096.
- Custom kernel allows direct fusion with RoPE application inside the attention loop, saving one full materialization of Q/K.

**Trade-off**: Triton kernel maintenance burden. Mitigated by pinned `triton==2.3.x` in `pyproject.toml`.

---

### ADR-003 · SLURM/MPI Native Detection over `torchrun`

**Decision**: `cluster_orchestrator.py` reads `SLURM_*` and `OMPI_*` env vars directly for rank/world_size bootstrap.

**Rationale**:
- `torchrun` introduces a rendezvous daemon — a single point of failure at 100+ node scale.
- Direct SLURM integration allows scheduler-native fault recovery (job step restart vs full job restart).
- Eliminates ~15s initialization overhead per training run from `torchrun` TCP store negotiation.

**Trade-off**: Requires explicit `srun` invocation in SLURM scripts. Documented in `infra/slurm/train.sbatch`.

---

### ADR-004 · Fused LayerNorm + Residual Add

**Decision**: Single Triton kernel combining `y = LayerNorm(x) + residual` rather than two sequential ops.

**Rationale**:
- Standard PyTorch: 2 memory reads (x, residual), 2 memory writes, 2 kernel launches, 2 SM occupancy windows.
- Fused kernel: 1 read of input, 1 write of output, 1 kernel launch — halves memory bandwidth for this op.
- In a 24-layer model, this op fires 48× per forward pass. Savings compound significantly at high throughput.

**Trade-off**: Harder to profile individually. Chrome trace instrumentation (`chrome_trace_analyzer.py`) compensates.

---

### ADR-005 · Weight-Tied LM Head

**Decision**: LM head shares weight matrix with token embedding layer.

**Rationale**:
- Saves `vocab_size × d_model` parameters (≈25M params for vocab=50k, d=512) — pure memory reduction.
- Press & Wolf (2016) show no performance degradation; widely adopted in GPT-2, LLaMA, etc.
- Reduces checkpoint size proportionally, benefiting atomic checkpoint writes.

**Trade-off**: Gradient flows through embedding from two sources. Handled correctly by PyTorch autograd — no action needed.

---

*See `/docs/adr/` for ADR-006 through ADR-015 covering: GQA configuration, BF16 AMP strategy, atomic checkpointing design, streaming data sharding, MFU normalization choice, KVCache eviction policy, INT8 calibration strategy, continuous batching queue design, and TUI rendering architecture.*

---

### Theoretical Foundations

Key mathematical results underpinning the implementation:

**Attention Memory Complexity** (`docs/math_rigor.md`):
Standard attention materializes the full `n × n` attention matrix — `O(n²)` memory. FlashAttention-v3 with online softmax computes attention in tiles, never materializing the full matrix — proven `O(n)` HBM footprint with identical numerical output.

**MFU Normalization** (`profiling/flop_calculator.py`):
Following Hoffmann et al. (Chinchilla), MFU is computed as:
```
MFU = (6 × N × tokens_per_second) / peak_hardware_TFLOPS
```
where `6N` accounts for both forward and backward pass FLOPs. This provides a hardware-agnostic efficiency metric comparable across GPU generations.

**BPE Compression** (`docs/bpe_math.md`):
Formal derivation of tokenizer compression ratio as a function of merge operations, with O-notation bounds on vocabulary construction time.

---

### Reproducibility

All experiments are fully reproducible:

```bash
# Seed control
make train-micro SEED=42

# Deterministic data sharding (rank-based, hash-stable)
# Configured in src/vanilla/data_sharder.py

# Checkpoint + resume
make train-small RESUME=checkpoints/step_10000.pt

# W&B run tracking
make train-small WANDB_PROJECT=fast-gpt-lab
```

CI enforces: unit tests, kernel correctness tests, MFU regression gate (fails if MFU drops >5% from baseline), and full type checking via `mypy --strict`.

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