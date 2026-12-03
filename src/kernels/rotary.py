"""
Fused Rotary Positional Embeddings (RoPE) — fast-gpt-lab

Implements the standard LLaMA/HF "rotate-half" RoPE convention:

    rotate_half(x) = cat([-x[..., D/2:], x[..., :D/2]], dim=-1)
    out = x * cos + rotate_half(x) * sin

with cos/sin of shape (T, D) whose two halves are equal (a proper rotation, so
the per-position vector norm is preserved). The Triton kernel is used on CUDA
when available; a pure-PyTorch reference is used everywhere else and is the
numerical ground truth for parity tests.
"""
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # CPU-only environments can still import this module
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _rope_fwd_kernel(
        X, COS, SIN, OUT,
        N_ROWS, T,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Apply rotate-half RoPE to a (N_ROWS, D) view of q or k, in-place-safe."""
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        mask = rows < N_ROWS
        t = rows % T

        half = D // 2
        dh = tl.arange(0, half)

        x1 = tl.load(X + rows[:, None] * D + dh[None, :], mask=mask[:, None], other=0.0)
        x2 = tl.load(X + rows[:, None] * D + (dh[None, :] + half), mask=mask[:, None], other=0.0)

        cos1 = tl.load(COS + t[:, None] * D + dh[None, :], mask=mask[:, None], other=1.0)
        cos2 = tl.load(COS + t[:, None] * D + (dh[None, :] + half), mask=mask[:, None], other=1.0)
        sin1 = tl.load(SIN + t[:, None] * D + dh[None, :], mask=mask[:, None], other=0.0)
        sin2 = tl.load(SIN + t[:, None] * D + (dh[None, :] + half), mask=mask[:, None], other=0.0)

        o1 = x1 * cos1 - x2 * sin1
        o2 = x2 * cos2 + x1 * sin2

        tl.store(OUT + rows[:, None] * D + dh[None, :], o1, mask=mask[:, None])
        tl.store(OUT + rows[:, None] * D + (dh[None, :] + half), o2, mask=mask[:, None])


def precompute_rope_freqs(
    head_dim: int,
    seq_len: int,
    base: float = 10000.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) of shape (seq_len, head_dim) for rotate-half RoPE."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (seq_len, half)
    cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1).to(dtype)
    sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1).to(dtype)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _rope_reference(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch rotate-half RoPE. x: (B, H, T, D); cos/sin: (T, D)."""
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return (x * cos) + (_rotate_half(x) * sin)


def _rope_triton(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the Triton RoPE kernel. x: (B, H, T, D); cos/sin: (T, D)."""
    orig_shape = x.shape
    D = x.shape[-1]
    T = x.shape[-2]
    x_rows = x.contiguous().view(-1, D)
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    out = torch.empty_like(x_rows)

    n_rows = x_rows.shape[0]
    block = 64
    grid = (triton.cdiv(n_rows, block),)
    _rope_fwd_kernel[grid](
        x_rows, cos_c, sin_c, out,
        n_rows, T,
        D=D, BLOCK=block,
    )
    return out.view(orig_shape)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply fused RoPE to queries and keys.

    Args:
        q, k:         (B, H, T, D)
        freqs_cos:    (T, D)
        freqs_sin:    (T, D)
    Returns:
        (q_rot, k_rot) with the same shapes.
    """
    use_triton = (
        _HAS_TRITON
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q.shape[-1] % 2 == 0
    )
    if use_triton:
        return _rope_triton(q, freqs_cos, freqs_sin), _rope_triton(k, freqs_cos, freqs_sin)
    return _rope_reference(q, freqs_cos, freqs_sin), _rope_reference(k, freqs_cos, freqs_sin)
