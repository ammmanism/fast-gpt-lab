import torch

from src.vanilla.config import GPTConfig
from src.vanilla.model import _HAS_FUSED_KERNELS, GPT


def _build(use_triton: bool, seed: int = 1234) -> GPT:
    cfg = GPTConfig(
        n_layer=2,
        n_head=2,
        n_embd=64,
        block_size=32,
        vocab_size=128,
        use_triton_kernels=use_triton,
    )
    torch.manual_seed(seed)
    return GPT(cfg)


def test_fused_kernels_are_importable():
    assert _HAS_FUSED_KERNELS, "fused kernel modules failed to import"


def test_model_parity_with_and_without_triton_kernels():
    torch.manual_seed(0)
    V, B, T = 128, 2, 8
    x = torch.randint(0, V, (B, T))
    y = torch.randint(0, V, (B, T))

    m_eager = _build(use_triton=False)
    m_fused = _build(use_triton=True)
    m_fused.load_state_dict(m_eager.state_dict())

    out_e, loss_e = m_eager(x, y)
    out_f, loss_f = m_fused(x, y)

    assert torch.allclose(out_e, out_f, atol=1e-5), "logits differ"
    assert torch.allclose(loss_e, loss_f, atol=1e-5), "loss differs"

    loss_e.backward()
    loss_f.backward()

    for (name, pe), (_, pf) in zip(m_eager.named_parameters(), m_fused.named_parameters()):
        assert pe.grad is not None and pf.grad is not None, f"missing grad for {name}"
        assert torch.allclose(pe.grad, pf.grad, atol=1e-4, rtol=1e-3), f"grad mismatch: {name}"
