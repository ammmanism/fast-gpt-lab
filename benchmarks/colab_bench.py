"""
Colab GPU Benchmark — fast-gpt-lab.

One command on a Google Colab GPU (free T4, or L4) measures everything the README can
honestly claim and writes the raw CSV/JSON backing it to benchmarks/results/
(base name = colab_<gpu>_<UTC timestamp>):
    <base>.json              environment + every measurement (source of truth)
    <base>_kernels.csv       Triton vs eager vs torch.compile sweep
    <base>_train_decode.csv  training tok/s + MFU, KV-cache decode latency

    python benchmarks/colab_bench.py --device cuda              # quick, ~10-15 min
    python benchmarks/colab_bench.py --device cpu --smoke --out-dir DIR   # CPU test

All values are measured at run time — nothing is hardcoded. Dtype auto-selects:
bfloat16 on Ampere+, float16 on T4/L4 (Turing/Ada have no bf16).
"""
import argparse
import csv
import json
import os
import platform
import sys
import time
import traceback
from contextlib import nullcontext

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bench_triton_vs_inductor import _bench_layernorm, _bench_swiglu  # noqa: E402

from src.vanilla.config import GPTConfig  # noqa: E402
from src.vanilla.model import GPT  # noqa: E402

# Vendor dense-fp16 specs (TFLOPS) — the MFU denominator only. Unknown GPU -> 0 -> MFU null.
PEAK_TFLOPS_FP16 = {"t4": 65, "l4": 121, "a10": 125, "v100": 125, "a100": 312, "l40": 362,
                    "rtx 4090": 165, "rtx 3090": 71}
# Kernel sweep at GPT-2-small dims (K=768): the regime the crossover claim is about.
SWIGLU_CONFIGS = [(m, 768, 2048) for m in (128, 256, 512, 1024, 2048, 4096, 8192)]
LN_CONFIGS = [(m, 768) for m in (128, 256, 512, 1024, 2048, 4096, 8192)]


def _peak_tflops(gpu_name: str) -> float:
    name = gpu_name.lower()
    return next((v for k, v in PEAK_TFLOPS_FP16.items() if k in name), 0.0)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _smoke_cfg() -> GPTConfig:
    return GPTConfig(n_layer=2, n_head=2, n_embd=64, block_size=64, vocab_size=256)


def env_info(device: torch.device, dtype: torch.dtype) -> dict:
    info = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": platform.python_version(), "torch": torch.__version__,
            "device": str(device), "dtype": str(dtype), "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        info.update(gpu_name=name, capability=".".join(map(str, torch.cuda.get_device_capability(0))),
                    cuda_version=torch.version.cuda, peak_tflops_fp16=_peak_tflops(name))
    try:
        import triton
        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = None
    return info


def bench_train(device, dtype, batch, seq_len, steps, peak_tflops, smoke=False) -> dict:
    """Training-step throughput + MFU, GPT-2 small (124M): fp32 weights + autocast."""
    cfg = _smoke_cfg() if smoke else GPTConfig.gpt2_small()
    model = GPT(cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, cfg.vocab_size, (batch, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch, seq_len), device=device)
    amp = torch.autocast(device.type, dtype=dtype) if device.type == "cuda" else nullcontext()

    def step():
        with amp:
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(3):
        step()
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    _sync(device)
    elapsed = time.perf_counter() - t0

    params = sum(p.numel() for p in model.parameters())
    tok_per_s = batch * seq_len * steps / elapsed
    return {"params_m": round(params / 1e6, 2), "batch": batch, "seq_len": seq_len, "steps": steps,
            "elapsed_s": round(elapsed, 3), "tok_per_s": round(tok_per_s, 1),
            "mfu_pct": round(tok_per_s * 6 * params / 1e12 / peak_tflops * 100, 2) if peak_tflops else None,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else None,
            "weights_dtype": "float32+autocast"}


def bench_decode(device, dtype, batch, prompt_len, new_tokens, smoke=False) -> dict:
    """Decode latency: KV cache vs full-context re-forward, greedy sampling."""
    cfg = _smoke_cfg() if smoke else GPTConfig.gpt2_small()
    model = GPT(cfg).to(device)
    if device.type == "cuda":
        model = model.to(dtype)  # fp16/bf16 weights on GPU; the KV cache follows
    model.eval()
    prompt = torch.randint(0, cfg.vocab_size, (batch, prompt_len), device=device)
    out = {"weights_dtype": str(dtype) if device.type == "cuda" else "float32"}

    def sample(logits):
        return logits[:, -1, :].argmax(dim=-1, keepdim=True)

    with torch.no_grad():
        caches = model.init_kv_caches(batch_size=batch, max_seq_len=cfg.block_size, device=device)
        model(prompt, caches=caches)  # warmup: kernel autotune + allocator
        caches.reset()

        _sync(device)
        t0 = time.perf_counter()
        logits, _ = model(prompt, caches=caches)  # prefill == time to first token
        _sync(device)
        out["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        token = sample(logits)
        for _ in range(new_tokens - 1):
            logits, _ = model(token, caches=caches)
            token = sample(logits)
        _sync(device)
        out["ms_per_token_cached"] = round((time.perf_counter() - t0) / max(new_tokens - 1, 1) * 1000, 3)

        seq = prompt
        t0 = time.perf_counter()
        for _ in range(new_tokens):
            logits, _ = model(seq[:, -cfg.block_size:])
            seq = torch.cat([seq, sample(logits)], dim=1)
        _sync(device)
        out["ms_per_token_no_cache"] = round((time.perf_counter() - t0) / new_tokens * 1000, 3)

    caches.reset()
    out["cached_speedup_x"] = round(out["ms_per_token_no_cache"] / out["ms_per_token_cached"], 2)
    return out


def _sweep(bench_fn, configs, op, dtype, device) -> list[dict]:
    rows = []
    for M, K, N in configs:
        try:
            rows.append(bench_fn(M, K, N, dtype, device))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        except Exception as exc:  # a failed config is recorded, not fatal
            rows.append({"op": op, "M": M, "K": K, "N": N, "dtype": str(dtype), "error": str(exc)[:200]})
    return rows


def run_kernel_sweep(dtype, device) -> list[dict]:
    """Triton vs eager vs torch.compile at GPT-2-small dims."""
    ln_call = lambda m, k, n, dt, dev: _bench_layernorm(m, n, dt, dev)  # noqa: E731 (signature adapter)
    return (_sweep(_bench_swiglu, SWIGLU_CONFIGS, "swiglu", dtype, device)
            + _sweep(ln_call, [(m, n, n) for m, n in LN_CONFIGS], "layernorm_residual", dtype, device))


def main() -> None:
    p = argparse.ArgumentParser(description="Colab T4/L4 empirical benchmark")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--out-dir", default="benchmarks/results")
    p.add_argument("--smoke", action="store_true", help="tiny sizes; verifies the pipeline on CPU")
    p.add_argument("--train-steps", type=int, default=10)
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("No CUDA device: this runtime has no GPU. In Colab: Runtime > Change runtime type > "
                         "T4 GPU, then re-run the clone cell (changing runtime restarts the VM and wipes /content).")
    if args.dtype == "auto":
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) \
            if device.type == "cuda" else torch.float32
    else:
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    env = env_info(device, dtype)
    print(f"[env] {json.dumps(env)}")

    tr_b, tr_t = (2, 32) if args.smoke else (8, 512)
    de_b, de_p, de_n = (1, 8, 4) if args.smoke else (1, 256, 32)
    train, decode = {"error": "skipped"}, {"error": "skipped"}
    try:
        train = bench_train(device, dtype, tr_b, tr_t, args.train_steps, env.get("peak_tflops_fp16", 0.0), args.smoke)
        print(f"[train] {json.dumps(train)}")
    except Exception:
        traceback.print_exc()
    try:
        decode = bench_decode(device, dtype, de_b, de_p, de_n, args.smoke)
        print(f"[decode] {json.dumps(decode)}")
    except Exception:
        traceback.print_exc()

    kernel_rows = run_kernel_sweep(dtype, device)
    for row in kernel_rows:
        print(f"[kernel] {json.dumps(row)}")

    os.makedirs(args.out_dir, exist_ok=True)
    gpu_tag = (env.get("gpu_name") or "cpu").lower().replace(" ", "_")
    base = os.path.join(args.out_dir, f"colab_{gpu_tag}_{time.strftime('%Y%m%d_%H%M%S')}")

    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "train": train, "decode": decode, "kernel_rows": kernel_rows}, f, indent=2)
    with open(base + "_kernels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in kernel_rows for k in row}))
        writer.writeheader()
        writer.writerows(kernel_rows)

    m = train.get("params_m", "?")
    metrics = [{"bench": "train", "setting": f"{m}M", "metric": k, "value": train.get(k), "unit": u}
               for k, u in (("tok_per_s", "tok/s"), ("mfu_pct", "%"), ("peak_vram_gb", "GB"))]
    metrics += [{"bench": "decode", "setting": s, "metric": k, "value": decode.get(src), "unit": u}
                for s, k, src, u in (("kv_cache", "ttft_ms", "ttft_ms", "ms"),
                                     ("kv_cache", "ms_per_token", "ms_per_token_cached", "ms"),
                                     ("no_cache", "ms_per_token", "ms_per_token_no_cache", "ms"),
                                     ("kv_cache", "speedup_x", "cached_speedup_x", "x"))]
    with open(base + "_train_decode.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bench", "setting", "metric", "value", "unit"])
        writer.writeheader()
        writer.writerows(metrics)

    print(f"[out] wrote {base}.json, _kernels.csv, _train_decode.csv")


if __name__ == "__main__":
    main()
