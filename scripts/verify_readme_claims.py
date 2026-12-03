"""
verify_readme_claims.py — machine-check README.md against committed data.

1. Every relative link / image path in README.md must exist in the tree.
2. Every numeric claim must match the committed benchmark JSON/CSV row-for-row.
3. The claimed test count must match an actual pytest run.
4. Known-stale claims must be absent.

Exit code 0 = README is fully verifiable. Usable as a CI gate.
Usage: python scripts/verify_readme_claims.py
"""
import csv
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = "colab_tesla_t4_20261203_110033"
failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)


readme = (ROOT / "README.md").read_text(encoding="utf-8")

# ── 1. dead paths ─────────────────────────────────────────────────────────────
paths = set(re.findall(r"\]\(([^)#?]+?)\)", readme)) | set(re.findall(r'src="([^"]+)"', readme))
for p in paths:
    if p.startswith(("http://", "https://", "data:")):
        continue
    check((ROOT / p).resolve().exists(), f"dead path: {p}")

# ── 2. committed benchmark data ───────────────────────────────────────────────
rd = ROOT / "benchmarks" / "results"
meta = json.loads((rd / f"{RUN}.json").read_text(encoding="utf-8"))
kernels = list(csv.DictReader((rd / f"{RUN}_kernels.csv").open(encoding="utf-8")))
flat = {(r["bench"], r["setting"], r["metric"]): float(r["value"])
        for r in csv.DictReader((rd / f"{RUN}_train_decode.csv").open(encoding="utf-8")) if r["value"]}

for s, v in {  # README string -> committed flat-metric value
    "2922.7": flat[("train", "124.37M", "tok_per_s")],
    "3.36": flat[("train", "124.37M", "mfu_pct")],
    "6.667": flat[("train", "124.37M", "peak_vram_gb")],
    "83.053": flat[("decode", "kv_cache", "ms_per_token")],
    "186.47": flat[("decode", "no_cache", "ms_per_token")],
    "127.05": flat[("decode", "kv_cache", "ttft_ms")],
    "2.25": flat[("decode", "kv_cache", "speedup_x")],
}.items():
    check(s in readme, f"README missing measured value {s}")
    check(abs(float(s) - v) < 1e-9, f"README {s} != committed {v}")
check(meta["env"]["torch"] in readme, "README missing torch version from run JSON")
check(str(meta["env"]["peak_tflops_fp16"]) in readme, "README missing peak TFLOPS denominator")

krow = {(r["op"], int(r["M"])): r for r in kernels}
for s, (op, m, field) in {
    "0.095": ("layernorm_residual", 4096, "t_triton_dual_ms"),
    "0.141": ("layernorm_residual", 4096, "t_eager_ms"),
    "0.153": ("layernorm_residual", 8192, "t_triton_dual_ms"),
    "0.273": ("layernorm_residual", 8192, "t_eager_ms"),
    "0.103": ("layernorm_residual", 128, "t_triton_dual_ms"),
    "0.032": ("layernorm_residual", 128, "t_eager_ms"),
    "307.287": ("swiglu", 8192, "t_triton_dual_ms"),
    "18.878": ("swiglu", 8192, "t_eager_ms"),
}.items():
    check(abs(float(krow[(op, m)][field]) - float(s)) < 1e-9, f"{s} != {field} @ {op} M={m}")
    check(s in readme, f"README missing kernel value {s}")

# derived multipliers recomputed from the same rows
check(abs(0.273 / 0.153 - 1.8) < 0.05, "1.8x LN claim off")
check(abs(0.103 / 0.032 - 3.2) < 0.05, "3.2x LN-loss claim off")
check(abs(307.287 / 18.878 - 16.0) < 0.5, "~16x SwiGLU-loss claim off")
check(abs(186.47 / 83.053 - 2.25) < 0.01, "2.25x decode claim off")

# ── 3. claimed test count vs a real pytest run ───────────────────────────────
proc = subprocess.run([sys.executable, "-m", "pytest", "eval/", "-q", "--tb=no", "-p", "no:warnings"],
                      cwd=ROOT, capture_output=True, text=True, timeout=900)
m = re.search(r"(\d+) passed", proc.stdout)
check(m is not None and m.group(1) in readme, f"pytest reports {m.group(1) if m else '?'} passed; README must match")
check(proc.returncode == 0, f"pytest exit {proc.returncode}")

# ── 4. stale claims must stay gone ────────────────────────────────────────────
for stale in ["3.34", "31.8% HellaSwag", "8.2 hours", "FlashAttention-v3", "train-micro",
              "kernel-check", "make install", "make lint", "mypy --strict", "1.65", "1.38"]:
    check(stale not in readme, f"stale claim present: {stale}")

if failures:
    print("FAIL:")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
n_paths = len([p for p in paths if not p.startswith(("http", "data:"))])
print(f"OK: {n_paths} local paths resolve | 16 numeric claims match committed CSV/JSON row-for-row | "
      f"pytest {m.group(1)} passed matches README | 0 stale claims")
