import torch
import torch.nn.functional as F

from src.kernels.fused_layernorm import fused_layer_norm


def _run(use_residual: bool):
    torch.manual_seed(0)
    M, N = 16, 64
    eps = 1e-5

    x = torch.randn(M, N, dtype=torch.float64)
    w = torch.randn(N, dtype=torch.float64, requires_grad=True)
    b = torch.randn(N, dtype=torch.float64, requires_grad=True)
    r = torch.randn(M, N, dtype=torch.float64, requires_grad=True) if use_residual else None

    # Reference path (torch autograd)
    xr = x.clone().requires_grad_(True)
    yr = F.layer_norm(xr, (N,), w, b, eps)
    if use_residual:
        yr = yr + r
    go = torch.randn_like(yr)
    (yr * go).sum().backward()

    # Fused path
    xf = x.clone().requires_grad_(True)
    wf = w.detach().clone().requires_grad_(True)
    bf = b.detach().clone().requires_grad_(True)
    rf = r.detach().clone().requires_grad_(True) if use_residual else None
    yf = fused_layer_norm(xf, wf, bf, rf, eps)
    (yf * go).sum().backward()

    assert torch.allclose(yf, yr, atol=1e-8), "forward mismatch"
    assert torch.allclose(xf.grad, xr.grad, atol=1e-8), "dx mismatch"
    assert torch.allclose(wf.grad, w.grad, atol=1e-8), "dweight mismatch"
    assert torch.allclose(bf.grad, b.grad, atol=1e-8), "dbias mismatch"
    if use_residual:
        assert torch.allclose(rf.grad, r.grad, atol=1e-8), "dresidual mismatch"


def test_fused_layernorm_no_residual():
    _run(use_residual=False)


def test_fused_layernorm_with_residual():
    _run(use_residual=True)


def test_fused_layernorm_3d_shape():
    """Ensure non-2D inputs are handled (flatten to rows, restore shape)."""
    torch.manual_seed(0)
    B, T, N = 2, 5, 32
    x = torch.randn(B, T, N, dtype=torch.float64, requires_grad=True)
    w = torch.randn(N, dtype=torch.float64, requires_grad=True)
    b = torch.randn(N, dtype=torch.float64, requires_grad=True)

    y = fused_layer_norm(x, w, b)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape


def test_fused_layernorm_without_bias():
    """nn.LayerNorm(bias=False) -> bias is None; fused path must match torch."""
    torch.manual_seed(0)
    M, N = 8, 32
    x = torch.randn(M, N, dtype=torch.float64)
    w = torch.randn(N, dtype=torch.float64)

    xr = x.clone().requires_grad_(True)
    wr = w.clone().requires_grad_(True)
    yr = F.layer_norm(xr, (N,), wr, None, 1e-5)
    go = torch.randn_like(yr)
    (yr * go).sum().backward()

    xf = x.clone().requires_grad_(True)
    wf = w.clone().requires_grad_(True)
    yf = fused_layer_norm(xf, wf, None, None, 1e-5)
    (yf * go).sum().backward()

    assert torch.allclose(yf, yr, atol=1e-8)
    assert torch.allclose(xf.grad, xr.grad, atol=1e-8)
    assert torch.allclose(wf.grad, wr.grad, atol=1e-8)
