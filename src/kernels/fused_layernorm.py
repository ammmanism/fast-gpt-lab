"""
Fused LayerNorm + Residual Add — fast-gpt-lab

Forward:  y = LayerNorm(x; weight, bias) + residual
Backward: analytic, implemented in eager PyTorch and verified against
          torch.nn.functional.layer_norm autograd.

On CUDA the forward runs a single-pass Triton kernel; the backward is computed
from the saved mean/rstd. On CPU a PyTorch reference path is used. `weight` and
`bias` may be None (as when `nn.LayerNorm(bias=False)` is used).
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
    def _layer_norm_fwd_fused(
        X, Y, W, B, Residual, Mean, Rstd,
        stride, N, eps,
        BLOCK_SIZE: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        row = tl.program_id(0)
        X += row * stride
        Y += row * stride

        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        x_centered = tl.where(mask, x - mean, 0.0)
        var = tl.sum(x_centered * x_centered, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)

        tl.store(Mean + row, mean)
        tl.store(Rstd + row, rstd)

        x_hat = x_centered * rstd
        w = tl.load(W + cols, mask=mask) if HAS_WEIGHT else 1.0
        b = tl.load(B + cols, mask=mask) if HAS_BIAS else 0.0
        y = x_hat * w + b

        if HAS_RESIDUAL:
            Residual += row * stride
            y = y + tl.load(Residual + cols, mask=mask)

        tl.store(Y + cols, y, mask=mask)


class FusedLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, residual=None, eps=1e-5):
        x_shape = x.shape
        N = x_shape[-1]
        x2 = x.reshape(-1, N)
        M = x2.shape[0]

        has_weight = weight is not None
        has_bias = bias is not None
        has_residual = residual is not None
        r2 = residual.reshape(-1, N) if has_residual else None

        use_triton = _HAS_TRITON and x2.is_cuda
        if use_triton:
            y = torch.empty_like(x2)
            mean = torch.empty((M,), dtype=torch.float32, device=x.device)
            rstd = torch.empty((M,), dtype=torch.float32, device=x.device)
            block = triton.next_power_of_2(N)
            dummy = torch.empty(0, device=x.device, dtype=x.dtype)
            _layer_norm_fwd_fused[(M,)](
                x2, y,
                weight if has_weight else dummy,
                bias if has_bias else dummy,
                r2 if has_residual else dummy,
                mean, rstd, x2.stride(0), N, eps,
                num_warps=4 if block < 2048 else 8,
                BLOCK_SIZE=block,
                HAS_RESIDUAL=has_residual,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
            )
        else:
            mean = x2.mean(dim=-1)
            var = x2.var(dim=-1, unbiased=False)
            rstd = torch.rsqrt(var + eps)
            x_hat = (x2 - mean[:, None]) * rstd[:, None]
            y = x_hat * weight if has_weight else x_hat
            if has_bias:
                y = y + bias
            if has_residual:
                y = y + r2

        dummy = torch.empty(0, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(
            x2,
            weight if has_weight else dummy,
            bias if has_bias else dummy,
            r2 if has_residual else dummy,
            mean,
            rstd,
        )
        ctx.has_weight = has_weight
        ctx.has_bias = has_bias
        ctx.has_residual = has_residual
        ctx.x_shape = x_shape
        return y.view(x_shape)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias, residual, mean, rstd = ctx.saved_tensors
        N = x.shape[-1]
        g = grad_output.reshape(-1, N)

        x_hat = (x - mean[:, None]) * rstd[:, None]
        dx_hat = g * weight if ctx.has_weight else g

        dweight = (g * x_hat).sum(dim=0) if ctx.has_weight else None
        dbias = g.sum(dim=0) if ctx.has_bias else None

        m1 = dx_hat.mean(dim=-1, keepdim=True)
        m2 = (dx_hat * x_hat).mean(dim=-1, keepdim=True)
        dx = rstd[:, None] * (dx_hat - m1 - x_hat * m2)

        dresidual = g if ctx.has_residual else None
        return dx.view(ctx.x_shape), dweight, dbias, dresidual, None


def fused_layer_norm(x, weight, bias, residual=None, eps=1e-5):
    return FusedLayerNorm.apply(x, weight, bias, residual, eps)
