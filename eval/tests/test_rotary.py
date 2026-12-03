import pytest
import torch

from src.kernels.rotary import (
    _HAS_TRITON,
    apply_rotary_emb,
    precompute_rope_freqs,
)


def test_rope_position_zero_is_identity():
    """At t=0, cos=1 and sin=0, so RoPE must leave the vector unchanged."""
    D, T = 64, 16
    cos, sin = precompute_rope_freqs(D, T)
    q = torch.randn(2, 4, T, D)
    k = torch.randn(2, 4, T, D)
    q_rot, k_rot = apply_rotary_emb(q, k, cos, sin)
    assert torch.allclose(q_rot[:, :, 0, :], q[:, :, 0, :], atol=1e-5)
    assert torch.allclose(k_rot[:, :, 0, :], k[:, :, 0, :], atol=1e-5)


def test_rope_preserves_vector_norm():
    """RoPE is a rotation, so ||x|| must be invariant at every position."""
    D, T = 64, 32
    cos, sin = precompute_rope_freqs(D, T)
    q = torch.randn(2, 3, T, D)
    k = torch.randn(2, 3, T, D)
    q_rot, k_rot = apply_rotary_emb(q, k, cos, sin)
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-4)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-4)


def test_rope_freqs_have_equal_halves():
    """rotate-half RoPE requires cos[:D/2] == cos[D/2:] and likewise for sin."""
    D = 32
    cos, sin = precompute_rope_freqs(D, 8)
    half = D // 2
    assert torch.allclose(cos[:, :half], cos[:, half:])
    assert torch.allclose(sin[:, :half], sin[:, half:])


@pytest.mark.skipif(not torch.cuda.is_available() or not _HAS_TRITON, reason="needs CUDA + Triton")
def test_rope_triton_matches_reference():
    from src.kernels.rotary import _rope_reference, _rope_triton

    D, T = 128, 64
    cos, sin = precompute_rope_freqs(D, T, device="cuda", dtype=torch.float16)
    q = torch.randn(2, 8, T, D, device="cuda", dtype=torch.float16)
    ref = _rope_reference(q, cos, sin)
    out = _rope_triton(q, cos, sin)
    assert torch.allclose(ref.float(), out.float(), atol=1e-2, rtol=1e-2)
