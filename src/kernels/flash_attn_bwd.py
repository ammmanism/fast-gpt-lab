"""
FlashAttention Triton backward — fast-gpt-lab (not yet implemented)

The forward Triton kernel lives in `src/kernels/flash_attention.py`. A real
backward (gradient accumulation without materialising the N x N matrix) is a
planned addition. Until then, training must use PyTorch SDPA, and this function
raises rather than returning uninitialised memory.
"""


def flash_attention_backward(q, k, v, out, dout, l_vec, scale):
    """
    Backward pass for the Triton FlashAttention kernel.

    Not implemented: training must go through torch SDPA (see
    `flash_attention()`), which handles autograd correctly.
    """
    raise NotImplementedError(
        "Triton FlashAttention backward is not implemented yet. "
        "Training uses torch SDPA; call flash_attention() with grad enabled."
    )
