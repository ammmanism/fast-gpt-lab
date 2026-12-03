import torch
import torch.nn.functional as F

from src.kernels.swiglu import FusedSwiGLULinear, fused_swiglu


def test_swiglu_forward_backward_matches_reference():
    torch.manual_seed(0)
    M, K, N = 8, 16, 32

    x = torch.randn(M, K, dtype=torch.float64)
    wg = torch.randn(K, N, dtype=torch.float64)
    wu = torch.randn(K, N, dtype=torch.float64)

    xr = x.clone().requires_grad_(True)
    wgr = wg.clone().requires_grad_(True)
    wur = wu.clone().requires_grad_(True)
    yr = F.silu(xr @ wgr) * (xr @ wur)
    go = torch.randn_like(yr)
    (yr * go).sum().backward()

    xf = x.clone().requires_grad_(True)
    wgf = wg.clone().requires_grad_(True)
    wuf = wu.clone().requires_grad_(True)
    yf = fused_swiglu(xf, wgf, wuf)
    (yf * go).sum().backward()

    assert torch.allclose(yf, yr, atol=1e-8), "forward mismatch"
    assert torch.allclose(xf.grad, xr.grad, atol=1e-8), "dx mismatch"
    assert torch.allclose(wgf.grad, wgr.grad, atol=1e-8), "dgate mismatch"
    assert torch.allclose(wuf.grad, wur.grad, atol=1e-8), "dup mismatch"


def test_swiglu_linear_module_is_trainable():
    torch.manual_seed(0)
    m = FusedSwiGLULinear(16, 32, 16).double()
    x = torch.randn(4, 5, 16, dtype=torch.float64, requires_grad=True)
    y = m(x)
    assert y.shape == (4, 5, 16)
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert m.gate_proj.weight.grad is not None
    assert m.up_proj.weight.grad is not None
    assert m.down_proj.weight.grad is not None
