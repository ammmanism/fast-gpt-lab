"""
record_demo_gif.py — real terminal capture rendered into a looping demo GIF.

Runs `python -m pytest eval/ -v --tb=no` via subprocess, captures the REAL
stdout, and streams it progressively (12 FPS, ~11 s) into
docs/assets/demo.gif at 960x540 with a dark terminal look. Nothing is
hardcoded: the frames show captured lines; the final banner shows the real
exit code and the real pytest summary.

Usage: uv run python scripts/record_demo_gif.py
"""
import pathlib
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "demo.gif"
W, H, FPS = 960, 540, 12
HEADER_S, STREAM_S, HOLD_S = 1.5, 6.5, 3.0
BG, PANEL, BORDER = "#0D1117", "#161B22", "#30363D"
TEXT, MUTED, GREEN, ORANGE, RED = "#E6EDF3", "#8B949E", "#3FB950", "#F78166", "#F85149"
DISPLAY_CMD = "python -m pytest eval/ -v --tb=no"
REAL_CMD = [sys.executable, "-m", "pytest", "eval/", "-v", "--tb=no", "-p", "no:warnings"]
MAX_CHARS, LINE_H = 118, 16


def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("consola.ttf", "Consolas.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    import matplotlib

    p = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono.ttf"
    return ImageFont.truetype(str(p), size)


def _line_color(line: str) -> str:
    if "PASSED" in line:
        return GREEN
    if "FAILED" in line or "ERROR" in line:
        return RED
    if line.startswith("====") or "skipped" in line:
        return MUTED
    return TEXT


def _frame(cmd_shown: str, lines: list[str], banner: str | None = None) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, W - 8, 36], 6, fill=PANEL, outline=BORDER)
    for i, c in enumerate((ORANGE, "#E3B341", GREEN)):
        d.ellipse([18 + i * 24, 16, 28 + i * 24, 26], fill=c)
    d.text((100, 15), "fast-gpt-lab - real terminal capture", font=_font(13), fill=MUTED)
    d.text((20, 52), f"$ {cmd_shown}", font=_font(15), fill=TEXT)
    y = 84
    for line in lines[-((H - 84 - 56) // LINE_H):]:
        d.text((20, y), line[:MAX_CHARS], font=_font(13), fill=_line_color(line))
        y += LINE_H
    if banner:
        d.rounded_rectangle([20, H - 46, W - 20, H - 16], 6, fill="#12261E", outline=GREEN)
        d.text((36, H - 38), banner, font=_font(14), fill=GREEN)
    return img


def main() -> None:
    print(f"[run] {' '.join(REAL_CMD)}")
    proc = subprocess.run(REAL_CMD, cwd=ROOT, capture_output=True, text=True, timeout=900)
    lines = [ln.rstrip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    m = re.search(r"(\d+ passed[^=\r\n]*)", proc.stdout or "")
    summary = m.group(1).strip() if m else f"exit {proc.returncode}"
    banner = f"exit code {proc.returncode}  |  {summary}  |  live-captured, nothing staged"
    print(f"[capture] {len(lines)} lines | exit {proc.returncode} | {summary}")

    frames: list[Image.Image] = []
    for k in range(int(HEADER_S * FPS)):  # type the command, 1.5 s
        shown = DISPLAY_CMD[: int(len(DISPLAY_CMD) * k / int(HEADER_S * FPS))]
        frames.append(_frame(shown + "\u2588", lines=[]))
    n = len(lines)
    for k in range(int(STREAM_S * FPS)):  # stream real output, 6.5 s
        shown = int(n * k / int(STREAM_S * FPS))
        frames.append(_frame(DISPLAY_CMD, lines=lines[:shown]))
    hold = _frame(DISPLAY_CMD, lines=lines, banner=banner)
    frames.extend([hold] * int(HOLD_S * FPS))  # green summary, 3.0 s

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:],
                   duration=int(1000 / FPS), loop=0, optimize=True)
    size = OUT.stat().st_size
    assert size < 1_500_000, f"demo.gif too large: {size/1e6:.2f} MB"
    print(f"[ok] docs/assets/demo.gif  {len(frames)} frames  {len(frames)/FPS:.1f}s  {size/1024:.0f} KB  "
          f"banner: {banner}")


if __name__ == "__main__":
    main()
