"""
Fused SwiGLU — fast-gpt-lab

Computes:  Out = silu(X @ W_gate) * (X @ W_up)

The Triton kernel fuses both GEMMs and the SiLU/multiply epilogue in one pass on
CUDA. A pure-PyTorch reference path is used on CPU and as the numerical ground
truth. The op is wrapped in an autograd.Function with an analytic backward so it
can be trained (the previous version was a raw Triton call that broke the graph).
"""
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _swiglu_fwd_kernel(
        X, W_gate, W_up, Out,
        M, N, K,
        stride_xm, stride_xk,
        stride_wgk, stride_wgn,
        stride_wuk, stride_wun,
        stride_om, stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc_gate = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        acc_up = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        wgate_ptrs = W_gate + offs_k[:, None] * stride_wgk + offs_n[None, :] * stride_wgn
        wup_ptrs = W_up + offs_k[:, None] * stride_wuk + offs_n[None, :] * stride_wun

        for k in range(0, K, BLOCK_K):
            x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & ((k + offs_k)[None, :] < K), other=0.0)
            wgate = tl.load(wgate_ptrs, mask=((k + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            wup = tl.load(wup_ptrs, mask=((k + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)

            acc_gate += tl.dot(x, wgate)
            acc_up += tl.dot(x, wup)

            x_ptrs += BLOCK_K * stride_xk
            wgate_ptrs += BLOCK_K * stride_wgk
            wup_ptrs += BLOCK_K * stride_wuk

        gate_activated = acc_gate * tl.sigmoid(acc_gate)
        out = gate_activated * acc_up

        out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, out, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _swiglu_reference(x, w_gate, w_up):
    g = x @ w_gate
    return torch.nn.functional.silu(g) * (x @ w_up)


class FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gate, w_up):
        assert x.dim() == 2, "fused_swiglu expects 2D input (M, K)"
        M, K = x.shape
        N = w_gate.shape[1]

        use_triton = _HAS_TRITON and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)
        if use_triton:
            x_c = x.contiguous()
            wg = w_gate.contiguous()
            wu = w_up.contiguous()
            out = torch.empty((M, N), dtype=x.dtype, device=x.device)
            block_m = block_n = 64
            block_k = 32
            grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
            _swiglu_fwd_kernel[grid](
                x_c, wg, wu, out,
                M, N, K,
                x_c.stride(0), x_c.stride(1),
                wg.stride(0), wg.stride(1),
                wu.stride(0), wu.stride(1),
                out.stride(0), out.stride(1),
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            )
        else:
            out = _swiglu_reference(x, w_gate, w_up)

        ctx.save_for_backward(x, w_gate, w_up)
        return out

    @staticmethod
    def backward(ctx, dh):
        x, w_gate, w_up = ctx.saved_tensors

        g = x @ w_gate
        u = x @ w_up
        sig = torch.sigmoid(g)
        s = g * sig

        du = dh * s
        ds = dh * u
        # d/dg [g * sigmoid(g)] = sigmoid(g) * (1 + g * (1 - sigmoid(g)))
        dg = ds * (sig * (1.0 + g * (1.0 - sig)))

        dx = dg @ w_gate.t() + du @ w_up.t()
        dw_gate = x.t() @ dg
        dw_up = x.t() @ du
        return dx, dw_gate, dw_up


def fused_swiglu(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """Out = silu(x @ w_gate) * (x @ w_up); differentiable w.r.t. all inputs."""
    return FusedSwiGLU.apply(x, w_gate, w_up)


class FusedSwiGLULinear(torch.nn.Module):
    """Drop-in SwiGLU FFN (gate/up/down) using the fused kernel when on CUDA."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.gate_proj = torch.nn.Linear(in_features, hidden_features, bias=bias)
        self.up_proj = torch.nn.Linear(in_features, hidden_features, bias=bias)
        self.down_proj = torch.nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading = x.shape[:-1]
        h = fused_swiglu(
            x.reshape(-1, x.size(-1)),
            self.gate_proj.weight.t(),
            self.up_proj.weight.t(),
        ).reshape(*leading, -1)
        return self.down_proj(h)
