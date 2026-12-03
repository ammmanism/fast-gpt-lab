"""
generate_readme_visuals.py — publication-grade README visuals from committed data.

Outputs into docs/assets/:
    benchmark_hero.png   1600x900   two-panel empirical summary
    architecture.png     1600x850   block architecture diagram

Every plotted value is read from committed files under benchmarks/results/; a
missing input raises before anything is drawn. Annotations (crossovers,
speedups) are computed from the data at run time — nothing is hardcoded.

Usage: uv run python scripts/generate_readme_visuals.py
"""
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
RUN = "colab_tesla_t4_20261203_110033"
HW = "Tesla T4 · torch 2.14.1+cu130 · bf16 · free Colab · run 2026-12-03"
BG, PANEL, GRID, BORDER = "#0D1117", "#161B22", "#21262D", "#30363D"
BLUE, GREEN, ORANGE, PURPLE = "#58A6FF", "#3FB950", "#F78166", "#D2A8FF"
TEXT, MUTED = "#E6EDF3", "#8B949E"


def _load():
    rd = ROOT / "benchmarks" / "results"
    for suffix in (".json", "_kernels.csv", "_train_decode.csv"):
        p = rd / f"{RUN}{suffix}"
        if not p.exists():
            raise AssertionError(f"missing committed benchmark input: {p}")
    meta = json.loads((rd / f"{RUN}.json").read_text(encoding="utf-8"))
    kernels = list(csv.DictReader((rd / f"{RUN}_kernels.csv").open(encoding="utf-8")))
    flat = {(r["bench"], r["setting"], r["metric"]): float(r["value"])
            for r in csv.DictReader((rd / f"{RUN}_train_decode.csv").open(encoding="utf-8")) if r["value"]}
    return meta, kernels, flat


def _style(ax):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.7)


def _panel_kernels(ax, kernels):
    ln = [r for r in kernels if r["op"] == "layernorm_residual"]
    m = [int(r["M"]) for r in ln]
    eager = [float(r["t_eager_ms"]) for r in ln]
    triton = [float(r["t_triton_dual_ms"]) for r in ln]
    _style(ax)
    ax.plot(m, eager, "o-", color=ORANGE, lw=2, label="PyTorch eager (F.layer_norm + residual)")
    ax.plot(m, triton, "s-", color=BLUE, lw=2, label="Triton fused LN+Residual (src/kernels)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("tokens M (B x T, log2)", color=MUTED, fontsize=8)
    ax.set_ylabel("time per call [ms, log]", color=MUTED, fontsize=8)
    ax.set_title("Fused LayerNorm+Residual: measured crossover", color=TEXT, fontsize=10)
    cross = next(mm for mm, e, t in zip(m, eager, triton) if t < e)
    ax.axvline(cross, color=PURPLE, ls="--", lw=1)
    ax.annotate(f"Triton wins above M={cross}", xy=(cross, max(triton)), xytext=(m[0], max(triton)),
                color=PURPLE, fontsize=8)
    ratio = eager[-1] / triton[-1]
    ax.annotate(f"{triton[-1]} vs {eager[-1]} ms\n{ratio:.2f}x faster at M={m[-1]}",
                xy=(m[-1], triton[-1]), xytext=(m[2], triton[0] * 0.9), color=GREEN, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.legend(loc="lower left", fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)


def _panel_decode(ax, flat):
    no_cache = flat[("decode", "no_cache", "ms_per_token")]
    cached = flat[("decode", "kv_cache", "ms_per_token")]
    ttft = flat[("decode", "kv_cache", "ttft_ms")]
    _style(ax)
    bars = ax.bar(["full re-forward\n(no cache)", "KV cache\n(src/vanilla/cache.py)"],
                  [no_cache, cached], color=[ORANGE, GREEN], width=0.55)
    for bar, v in zip(bars, [no_cache, cached]):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v} ms", ha="center", va="bottom",
                color=TEXT, fontsize=10, fontweight="bold")
    ax.set_ylim(0, no_cache * 1.30)
    ax.set_ylabel("decode latency [ms/token]", color=MUTED, fontsize=8)
    ax.set_title("124M decode, 256-token prompt (greedy)", color=TEXT, fontsize=10)
    ax.annotate(f"{no_cache / cached:.2f}x faster", xy=(1, cached), xytext=(0.18, no_cache * 1.18),
                color=GREEN, fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.text(0.5, -0.24, f"TTFT (prefill) = {ttft} ms", transform=ax.transAxes, ha="center",
            color=MUTED, fontsize=8)


def benchmark_hero():
    _, kernels, flat = _load()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor(BG)
    _panel_kernels(axes[0], kernels)
    _panel_decode(axes[1], flat)
    fig.suptitle("fast-gpt-lab — every number below traces to a committed CSV",
                 color=TEXT, fontsize=12, fontweight="bold")
    fig.text(0.5, 0.015,
             f"Sources: benchmarks/results/{RUN}.json · _kernels.csv · _train_decode.csv  |  {HW}",
             ha="center", color=MUTED, fontsize=6.5)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.17, wspace=0.28)
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / "benchmark_hero.png", facecolor=BG)
    plt.close(fig)


def _box(ax, x, y, w, h, label, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=1.2", linewidth=1.2,
                                edgecolor=edge, facecolor=PANEL))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", color=TEXT, fontsize=7.5)


def _arrow(ax, a, b, label="", color=MUTED, style="-"):
    (x1, y1, *_), (x2, y2, *_) = a, b
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color=color, lw=1.1, linestyle=style,
                                 connectionstyle="arc3,rad=0.06"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 2.4, label, ha="center", color=color, fontsize=6.5)


def architecture():
    fig, ax = plt.subplots(figsize=(8, 4.25), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 88)
    b = {
        "cfg":   (4, 72, "configs/\ngpt2_small.yaml", MUTED),
        "train": (36, 72, "src/vanilla/train.py\nAdamW + autocast", BLUE),
        "tui":   (4, 44, "deploy/tui.py\nrich chat client", MUTED),
        "api":   (4, 18, "deploy/api.py\nFastAPI + SSE", GREEN),
        "model": (68, 44, "src/vanilla/model.py\nGPT · SwiGLU · PreNorm\nuse_triton_kernels", BLUE),
        "cache": (68, 14, "src/vanilla/cache.py\nKVCacheStack (per layer)\ninference only", PURPLE),
        "kern":  (116, 62, "src/kernels/\nswiglu · fused_layernorm\nrotary (analytic bwd)", ORANGE),
        "sdpa":  (116, 36, "F.scaled_dot_product_\nattention (is_causal=True)\ntraining path", GREEN),
        "bench": (116, 12, "benchmarks/colab_bench.py\nbenchmarks/results/\n*.json + *_kernels.csv", ORANGE),
    }
    for x, y, label, edge in b.values():
        _box(ax, x, y, 30, 12, label, edge)
    a = {k: (v[0] + 15, v[1] + 6) for k, v in b.items()}
    _arrow(ax, a["cfg"], a["train"], "--config", color=MUTED)
    _arrow(ax, a["train"], a["model"], "grads", color=BLUE)
    _arrow(ax, a["tui"], a["api"], "SSE", color=MUTED)
    _arrow(ax, a["api"], a["model"], "generate()", color=GREEN)
    _arrow(ax, a["model"], a["cache"], "decode step\n(1 token)", color=PURPLE)
    _arrow(ax, a["kern"], a["model"], "fused LN/SwiGLU/RoPE", color=ORANGE)
    _arrow(ax, a["model"], a["sdpa"], "attention", color=GREEN)
    _arrow(ax, a["sdpa"], a["bench"], "measured", color=ORANGE, style="--")
    ax.set_title("fast-gpt-lab module flow — Triton forward kernels, SDPA training path, per-layer KV cache",
                 color=TEXT, fontsize=10, pad=12)
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / "architecture.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    benchmark_hero()
    architecture()
    for name, want in (("benchmark_hero.png", (1600, 900)), ("architecture.png", (1600, 850))):
        p = ASSETS / name
        from PIL import Image

        with Image.open(p) as im:
            assert im.size == want, f"{name}: {im.size} != {want}"
        assert p.stat().st_size > 40_000, f"{name} too small: {p.stat().st_size} bytes"
        print(f"[ok] docs/assets/{name}  {want[0]}x{want[1]}  {p.stat().st_size/1024:.0f} KB")
