"""
FP8/INT8 Quantization Benchmark - fast-gpt-lab
Compares throughput & memory vs FP16 baseline across quantization modes.
Steals the legit idea from omni-infer without the fake scope.
"""
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from benchmarks.benchmark_suite import BenchmarkSuite
from profiling.memory_auditor import MemoryAuditor
from profiling.mfu import PEAK_TFLOPS, MFUProfiler
from src.kernels.fp8_utils import FP8Context, estimate_fp8_savings, is_fp8_available
from src.kernels.quantization import QuantizedLinear, dequantize_int8, quantize_int8
from src.vanilla.config import GPTConfig
from src.vanilla.model import GPT


@dataclass
class QuantBenchmarkConfig:
    """Configuration for quantization benchmark."""
    model_config: GPTConfig = field(default_factory=GPTConfig.gpt2_small)
    batch_size: int = 4
    seq_len: int = 1024
    warmup_steps: int = 5
    benchmark_steps: int = 20
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16


@dataclass
class QuantBenchmarkResult:
    """Results from a single quantization mode benchmark."""
    mode: str
    tokens_per_sec: float
    peak_memory_gb: float
    allocated_memory_gb: float
    mfu_percent: float
    model_size_mb: float
    speedup_vs_fp16: float = 1.0
    memory_savings_vs_fp16: float = 0.0


class QuantizedGPTWrapper(nn.Module):
    """
    Wrapper that applies INT8 weight quantization to a GPT model.
    Replaces Linear layers with QuantizedLinear equivalents.
    """
    def __init__(self, model: GPT):
        super().__init__()
        self.config = model.config
        self._model = self._quantize_model(model)
    
    def _quantize_model(self, model: nn.Module) -> nn.Module:
        """Recursively replace Linear layers with QuantizedLinear equivalents."""
        for name, child in list(model.named_children()):
            if isinstance(child, nn.Linear):
                if "wte" not in name and "wpe" not in name and "lm_head" not in name:
                    setattr(model, name, QuantizedLinear.from_linear(child))
            else:
                self._quantize_model(child)
        return model
    
    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)


def create_fp8_model(model: GPT, enabled: bool = True) -> GPT:
    """Create FP8-enabled model (requires transformer-engine)."""
    if not is_fp8_available():
        print("[WARN] FP8 requested but transformer-engine not available - using bf16")
        return model
    model.config.use_fp8 = True
    return model


def benchmark_mode(
    name: str,
    model: nn.Module,
    config: QuantBenchmarkConfig,
    fp8_context: Optional[FP8Context] = None,
) -> QuantBenchmarkResult:
    """Run benchmark for a specific quantization mode."""
    model.eval()
    model.to(config.device)
    
    # MFU profiler
    mfu_profiler = MFUProfiler(
        model=model,
        batch_size=config.batch_size,
        seq_len=config.seq_len,
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )
    
    # Create dummy input
    x = torch.randint(0, config.model_config.vocab_size, (config.batch_size, config.seq_len), device=config.device)
    
    # Warmup
    print(f"\n[WARMUP] Warming up {name}...")
    with torch.no_grad():
        if torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=config.dtype):
                for _ in range(config.warmup_steps):
                    if fp8_context:
                        with fp8_context:
                            _ = model(x)
                    else:
                        _ = model(x)
        else:
            for _ in range(config.warmup_steps):
                _ = model(x)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    
    # Benchmark
    print(f"[BENCH] Benchmarking {name} ({config.benchmark_steps} steps)...")
    mfu_profiler.start_step()
    
    with torch.no_grad():
        if torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=config.dtype):
                for _ in range(config.benchmark_steps):
                    if fp8_context:
                        with fp8_context:
                            _ = model(x)
                    else:
                        _ = model(x)
        else:
            for _ in range(config.benchmark_steps):
                _ = model(x)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Get metrics
    report = mfu_profiler.end_step(0)
    mem_stats = MFUProfiler.__dict__.get('_last_mem_stats', {}) if hasattr(MFUProfiler, '__dict__') else {}
    
    # Actually get memory stats
    peak_mem = 0.0
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        alloc_mem = torch.cuda.memory_allocated() / 1e9
    else:
        import sys
        alloc_mem = 0.0
    
    # Calculate model size based on actual quantization
    total_params = sum(p.numel() for p in model.parameters())
    if "fp8" in name.lower():
        # FP8 uses 1 byte per weight
        model_size_mb = total_params * 1 / 1e6
    elif "int8" in name.lower():
        # INT8 uses 1 byte per quantized weight
        model_size_mb = total_params * 1 / 1e6
    else:
        # FP16/BF16 uses 2 bytes per weight
        model_size_mb = total_params * 2 / 1e6
    
    return QuantBenchmarkResult(
        mode=name,
        tokens_per_sec=report.tokens_per_sec,
        peak_memory_gb=peak_mem,
        allocated_memory_gb=alloc_mem,
        mfu_percent=report.mfu * 100,
        model_size_mb=model_size_mb,
    )


def run_quantization_benchmark(config: Optional[QuantBenchmarkConfig] = None) -> list[QuantBenchmarkResult]:
    """
    Run full quantization benchmark suite.
    
    Modes tested:
    - FP16/BF16 (baseline)
    - FP8 (E4M3/E5M2 via Transformer Engine) 
    - INT8 (symmetric per-tensor weight quantization)
    """
    if config is None:
        config = QuantBenchmarkConfig()
    
    print("=" * 70)
    print("FP8/INT8 Quantization Benchmark - fast-gpt-lab")
    print("=" * 70)
    print(f"Model: {config.model_config}")
    print(f"Batch: {config.batch_size}, Seq: {config.seq_len}")
    print(f"Device: {config.device}, Dtype: {config.dtype}")
    print(f"FP8 Available: {is_fp8_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 70)
    
    results = []
    baseline_result = None
    
    # 1. FP16/BF16 Baseline
    print("\n[1/3] FP16/BF16 Baseline")
    model_fp16 = GPT(config.model_config)
    baseline_result = benchmark_mode("FP16/BF16", model_fp16, config)
    baseline_result.speedup_vs_fp16 = 1.0
    baseline_result.memory_savings_vs_fp16 = 0.0
    results.append(baseline_result)
    
    # 2. FP8 (if available)
    if is_fp8_available():
        print("\n[2/3] FP8 (Transformer Engine)")
        model_fp8 = GPT(config.model_config)
        model_fp8 = create_fp8_model(model_fp8, enabled=True)
        fp8_ctx = FP8Context(enabled=True)
        fp8_result = benchmark_mode("FP8", model_fp8, config, fp8_ctx)
        
        if baseline_result:
            fp8_result.speedup_vs_fp16 = fp8_result.tokens_per_sec / baseline_result.tokens_per_sec
            if baseline_result.peak_memory_gb > 0:
                fp8_result.memory_savings_vs_fp16 = (
                    (baseline_result.peak_memory_gb - fp8_result.peak_memory_gb) / baseline_result.peak_memory_gb * 100
                )
        results.append(fp8_result)
    else:
        print("\n[2/3] FP8 - SKIPPED (transformer-engine not installed)")
        model_fp8 = GPT(config.model_config)
        savings = estimate_fp8_savings(model_fp8)
        print(f"   Theoretical FP8 savings: {savings['savings_pct']:.1f}% ({savings['savings_mb']:.0f} MB)")
    
    # 3. INT8 Weight Quantization
    print("\n[3/3] INT8 Weight Quantization")
    model_int8 = GPT(config.model_config)
    quantized_model = QuantizedGPTWrapper(model_int8)
    int8_result = benchmark_mode("INT8", quantized_model, config)
    
    if baseline_result:
        int8_result.speedup_vs_fp16 = int8_result.tokens_per_sec / baseline_result.tokens_per_sec
        if baseline_result.peak_memory_gb > 0:
            int8_result.memory_savings_vs_fp16 = (
                (baseline_result.peak_memory_gb - int8_result.peak_memory_gb) / baseline_result.peak_memory_gb * 100
            )
    results.append(int8_result)
    
    return results


def print_results_table(results: list[QuantBenchmarkResult]):
    """Print formatted benchmark results."""
    print("\n" + "=" * 100)
    print("QUANTIZATION BENCHMARK RESULTS")
    print("=" * 100)
    print(f"{'Mode':<12} {'Tokens/s':>12} {'Peak VRAM':>10} {'Alloc VRAM':>11} {'MFU':>7} {'Model Size':>11} {'Speedup':>9} {'Mem Save':>9}")
    print(f"{'':<12} {'':>12} {'(GB)':>10} {'(GB)':>11} {'(%)':>7} {'(MB)':>11} {'(vs FP16)':>9} {'(vs FP16)':>9}")
    print("-" * 100)
    
    for r in results:
        print(
            f"{r.mode:<12} "
            f"{r.tokens_per_sec:>12,.0f} "
            f"{r.peak_memory_gb:>10.2f} "
            f"{r.allocated_memory_gb:>11.2f} "
            f"{r.mfu_percent:>7.1f} "
            f"{r.model_size_mb:>11.2f} "
            f"{r.speedup_vs_fp16:>8.2f}x "
            f"{r.memory_savings_vs_fp16:>8.1f}%"
        )
    print("=" * 100)


def save_results_csv(results: list[QuantBenchmarkResult], path: str = "quantization_benchmark_results.csv"):
    """Save results to CSV."""
    import pandas as pd
    df = pd.DataFrame([{
        "mode": r.mode,
        "tokens_per_sec": r.tokens_per_sec,
        "peak_memory_gb": r.peak_memory_gb,
        "allocated_memory_gb": r.allocated_memory_gb,
        "mfu_percent": r.mfu_percent,
        "model_size_mb": r.model_size_mb,
        "speedup_vs_fp16": r.speedup_vs_fp16,
        "memory_savings_vs_fp16_pct": r.memory_savings_vs_fp16,
    } for r in results])
    df.to_csv(path, index=False)
    print(f"\nSaved results to {path}")


def main():
    """Main entry point for quantization benchmark."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FP8/INT8 Quantization Benchmark")
    parser.add_argument("--model", choices=["micro", "small", "medium", "large", "xl"], default="small")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--output", default="quantization_benchmark_results.csv")
    
    args = parser.parse_args()
    
    model_presets = {
        "micro": GPTConfig.micro(),
        "small": GPTConfig.gpt2_small(),
        "medium": GPTConfig.gpt2_medium(),
        "large": GPTConfig.gpt2_large(),
        "xl": GPTConfig.gpt2_xl(),
    }
    
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    
    config = QuantBenchmarkConfig(
        model_config=model_presets[args.model],
        batch_size=args.batch,
        seq_len=args.seq,
        warmup_steps=args.warmup,
        benchmark_steps=args.steps,
        device=args.device,
        dtype=dtype_map[args.dtype],
    )
    
    results = run_quantization_benchmark(config)
    print_results_table(results)
    save_results_csv(results, args.output)
    
    print("\nSUMMARY")
    print("-" * 50)
    for r in results:
        if r.mode != "FP16/BF16":
            print(f"  {r.mode}: {r.speedup_vs_fp16:.2f}x throughput, {r.memory_savings_vs_fp16:.1f}% memory savings")


if __name__ == "__main__":
    main()
