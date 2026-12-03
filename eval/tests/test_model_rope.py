import torch

from src.vanilla.config import GPTConfig
from src.vanilla.model import GPT


def test_model_with_rope():
    """Verify model with use_rope=True has correct parameter count and forward works."""
    cfg = GPTConfig(
        n_layer=2,
        n_head=2,
        n_embd=64,
        block_size=32,
        vocab_size=128,
        use_rope=True,
    )
    m = GPT(cfg)
    # Should NOT have wpe when using RoPE
    assert "wpe" not in m.transformer, "wpe should not exist when use_rope=True"
    assert hasattr(m, "rope_cos"), "rope_cos buffer should exist"
    assert hasattr(m, "rope_sin"), "rope_sin buffer should exist"
    head_dim = cfg.n_embd // cfg.n_head
    assert m.rope_cos.shape == (32, head_dim), f"rope_cos shape mismatch: {m.rope_cos.shape}"
    assert m.rope_sin.shape == (32, head_dim), f"rope_sin shape mismatch: {m.rope_sin.shape}"

    # Forward pass
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    logits, loss = m(x, y)
    assert logits.shape == (2, 16, 128)
    assert loss is not None
    loss.backward()
    assert m.transformer["wte"].weight.grad is not None

    # Generate
    gen = m.generate(x[:1], max_new_tokens=5)
    assert gen.shape == (1, 16 + 5)


def test_model_without_rope():
    """Verify model with use_rope=False (default) still has wpe and works."""
    cfg = GPTConfig(
        n_layer=2,
        n_head=2,
        n_embd=64,
        block_size=32,
        vocab_size=128,
        use_rope=False,
    )
    m = GPT(cfg)
    assert "wpe" in m.transformer, "wpe should exist when use_rope=False"
    assert not hasattr(m, "rope_cos"), "rope_cos should not exist when use_rope=False"

    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    logits, loss = m(x, y)
    assert logits.shape == (2, 16, 128)
    loss.backward()

    gen = m.generate(x[:1], max_new_tokens=5)
    assert gen.shape == (1, 16 + 5)


def test_rope_vs_learned_pos_same_param_count():
    """RoPE and learned positions should have comparable parameter counts (no wpe in RoPE)."""
    cfg_base = dict(n_layer=2, n_head=2, n_embd=64, block_size=32, vocab_size=128)
    m_rope = GPT(GPTConfig(**cfg_base, use_rope=True))
    m_learned = GPT(GPTConfig(**cfg_base, use_rope=False))

    # RoPE model should have fewer params (no wpe embedding)
    params_rope = sum(p.numel() for p in m_rope.parameters())
    params_learned = sum(p.numel() for p in m_learned.parameters())
    wpe_params = 32 * 64  # block_size * n_embd

    # Difference should be approximately wpe params (within a small margin)
    diff = params_learned - params_rope
    assert abs(diff - wpe_params) < 100, f"param diff {diff} != wpe {wpe_params}"
