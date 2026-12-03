"""
fast_gpt_minimal.py — a 10-minute, single-file tour of fast-gpt-lab.

    python fast_gpt_minimal.py                # parity check + training-step timing
    python fast_gpt_minimal.py --parity-only  # correctness only
    python fast_gpt_minimal.py --bench-only    # timing only

It builds a small GPT twice — once with eager PyTorch ops, once with the fused
LayerNorm + SwiGLU kernels wired in via `use_triton_kernels` — and verifies that
logits and every parameter gradient match. It then times one training step and
writes `benchmarks/data/minimal_repro.csv`. Runs on CPU (reference paths) or
CUDA (Triton kernels).
"""
import argparse
import csv
import os
import time

import torch

from src.vanilla.config import GPTConfig
from src.vanilla.model import GPT


def _make(use_triton: bool, cfg: GPTConfig) -> GPT:
    cfg = GPTConfig(**{**cfg.__dict__, "use_triton_kernels": use_triton})
    return GPT(cfg)


def _tiny_cfg(device: str) -> GPTConfig:
    if device == "cuda":
        return GPTConfig.gpt2_small()
    return GPTConfig(n_layer=4, n_head=4, n_embd=256, block_size=256, vocab_size=1024)


def verify_parity(cfg: GPTConfig) -> float:
    torch.manual_seed(0)
    m_eager = _make(False, cfg)
    m_fused = _make(True, cfg)
    m_fused.load_state_dict(m_eager.state_dict())

    V = cfg.vocab_size
    x = torch.randint(0, V, (2, 16))
    y = torch.randint(0, V, (2, 16))

    out_e, loss_e = m_eager(x, y)
    out_f, loss_f = m_fused(x, y)
    logit_diff = (out_e - out_f).abs().max().item()

    loss_e.backward()
    loss_f.backward()
    grad_diff = max(
        (pe.grad - pf.grad).abs().max().item()
        for pe, pf in zip(m_eager.parameters(), m_fused.parameters())
        if pe.grad is not None
    )

    print(f"[parity] max logit diff = {logit_diff:.2e}")
    print(f"[parity] max grad  diff = {grad_diff:.2e}")
    return max(logit_diff, grad_diff)


def benchmark(cfg: GPTConfig, device: str, steps: int, batch: int, seq_len: int) -> dict:
    model = _make(True, cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    V = cfg.vocab_size
    x = torch.randint(0, V, (batch, seq_len), device=device)
    y = torch.randint(0, V, (batch, seq_len), device=device)

    for _ in range(2):  # warmup
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(steps):
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    tokens = batch * seq_len * steps
    tok_per_sec = tokens / elapsed
    params = sum(p.numel() for p in model.parameters())
    flops_per_token = 6 * params
    peak_tflops = 312.0 if device == "cuda" else 0.0
    mfu = (tok_per_sec * flops_per_token / 1e12) / peak_tflops * 100 if peak_tflops else 0.0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0

    row = {
        "device": device,
        "params_m": round(params / 1e6, 2),
        "batch": batch,
        "seq_len": seq_len,
        "steps": steps,
        "tok_per_sec": round(tok_per_sec, 1),
        "peak_vram_gb": round(peak_gb, 3),
        "mfu_pct": round(mfu, 1),
    }
    print(f"[bench] {tok_per_sec:,.1f} tok/s  {params/1e6:.1f}M params  "
          f"{peak_gb:.2f} GB  {mfu:.1f}% MFU")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = _tiny_cfg(device)
    print(f"device={device}  config={cfg}")

    if not args.bench_only:
        diff = verify_parity(cfg)
        if diff > 1e-3:
            raise SystemExit(f"PARITY FAILED: max diff {diff:.2e}")

    if not args.parity_only:
        row = benchmark(cfg, device, args.steps, args.batch, args.seq_len)
        os.makedirs("benchmarks/data", exist_ok=True)
        path = "benchmarks/data/minimal_repro.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        print(f"[csv] wrote {path}")


if __name__ == "__main__":
    main()
