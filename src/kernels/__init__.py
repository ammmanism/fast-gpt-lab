"""
__init__.py — src/kernels package
"""
try:
    from .flash_attention import FlashAttentionV3, flash_attention
except ImportError:
    # Optional-acceleration fallbacks; every use site guards with `is not None`.
    FlashAttentionV3 = None  # type: ignore[assignment, misc]
    flash_attention = None  # type: ignore[assignment]

try:
    from .fp8_utils import FP8Context, is_fp8_available
except ImportError:
    FP8Context = None  # type: ignore[assignment, misc]

    def is_fp8_available() -> bool:
        return False

try:
    from .swiglu import FusedSwiGLULinear, fused_swiglu
except ImportError:
    FusedSwiGLULinear = None  # type: ignore[assignment, misc]
    fused_swiglu = None  # type: ignore[assignment]

from .quantization import (
    QuantizedLinear,
    dequantize_int8,
    dequantize_int8_per_channel,
    estimate_quantization_savings,
    quantize_int8,
    quantize_int8_per_channel,
    quantize_model_int8,
)

__all__ = [
    "quantize_int8", "dequantize_int8",
    "quantize_int8_per_channel", "dequantize_int8_per_channel",
    "QuantizedLinear", "quantize_model_int8", "estimate_quantization_savings",
]
if FlashAttentionV3 is not None:
    __all__ += ["flash_attention", "FlashAttentionV3"]
if FusedSwiGLULinear is not None:
    __all__ += ["fused_swiglu", "FusedSwiGLULinear"]
if FP8Context is not None:
    __all__ += ["FP8Context", "is_fp8_available"]
