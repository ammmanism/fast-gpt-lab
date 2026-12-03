"""
KV-cache correctness tests — fast-gpt-lab.

The KV cache must be *numerically equivalent* to re-running the full context:
a decode step that reuses cached keys/values has to produce the same logits as
a full forward pass over the same prefix.  These tests pin that equivalence
for both positional-embedding schemes, for chunked prefill, and for sampling.
"""
import pytest
import torch

from src.vanilla.config import GPTConfig
from src.vanilla.model import GPT

ATOL = 1e-4


def _build(use_rope: bool = False, seed: int = 0) -> GPT:
    cfg = GPTConfig(
        n_layer=2,
        n_head=2,
        n_embd=64,
        block_size=32,
        vocab_size=128,
        use_rope=use_rope,
    )
    torch.manual_seed(seed)
    model = GPT(cfg)
    model.eval()
    return model


def test_init_kv_caches_shapes():
    model = _build()
    caches = model.init_kv_caches(batch_size=3, max_seq_len=16)

    assert len(caches) == model.config.n_layer
    head_dim = model.config.n_embd // model.config.n_head
    for layer in caches.layers:
        assert layer.k_cache.shape == (3, model.config.n_head, 16, head_dim)
        assert layer.v_cache.shape == (3, model.config.n_head, 16, head_dim)
    assert caches.seq_len == 0


def test_cache_seq_len_tracks_decoded_tokens():
    model = _build()
    caches = model.init_kv_caches(batch_size=1, max_seq_len=32)
    assert caches.seq_len == 0

    model(torch.randint(0, 128, (1, 4)), caches=caches)
    assert caches.seq_len == 4

    model(torch.randint(0, 128, (1, 1)), caches=caches)
    assert caches.seq_len == 5

    caches.reset()
    assert caches.seq_len == 0


@pytest.mark.parametrize("use_rope", [False, True])
def test_cached_decode_step_matches_full_forward(use_rope):
    """Each cached decode step must match a full re-forward over the same prefix."""
    model = _build(use_rope=use_rope)
    prompt = torch.randint(0, 128, (2, 6))
    caches = model.init_kv_caches(batch_size=2, max_seq_len=32)

    # ── Prefill: cached logits == full-forward logits ────────────────────────
    logits_cached, _ = model(prompt, caches=caches)
    logits_full, _ = model(prompt)
    assert torch.allclose(logits_cached, logits_full, atol=ATOL)

    # ── Decode steps ─────────────────────────────────────────────────────────
    current = prompt
    for _ in range(4):
        token = logits_full[:, -1, :].argmax(dim=-1, keepdim=True)
        current = torch.cat([current, token], dim=1)

        logits_cached, _ = model(token, caches=caches)
        logits_full, _ = model(current)
        assert torch.allclose(logits_cached, logits_full, atol=ATOL), "cached decode != full forward"


@pytest.mark.parametrize("use_rope", [False, True])
def test_chunked_prefill_matches_full_forward(use_rope):
    """Prefilling in two chunks (bottom-right aligned causal mask) must match one full pass."""
    model = _build(use_rope=use_rope)
    full = torch.randint(0, 128, (2, 8))
    caches = model.init_kv_caches(batch_size=2, max_seq_len=32)

    model(full[:, :5], caches=caches)
    logits_cached, _ = model(full[:, 5:], caches=caches)

    logits_full, _ = model(full)
    assert torch.allclose(logits_cached, logits_full, atol=ATOL)


def test_generate_with_cache_matches_full_context():
    """Greedy generation must produce identical tokens with and without the cache."""
    model = _build()
    prompt = torch.randint(0, 128, (2, 5))

    cached = model.generate(prompt, max_new_tokens=6, top_k=1)
    full = model.generate(prompt, max_new_tokens=6, top_k=1, use_cache=False)

    assert cached.shape == (2, 11)
    assert torch.equal(cached, full)


def test_generate_with_cache_feeds_only_new_tokens(monkeypatch):
    """The cached generator must prefill once and then feed a single token per step."""
    model = _build()
    calls = []
    original = GPT.forward

    def spy(self, idx, targets=None, caches=None):
        calls.append((idx.shape[1], caches is not None))
        return original(self, idx, targets=targets, caches=caches)

    monkeypatch.setattr(GPT, "forward", spy)
    model.generate(torch.randint(0, 128, (1, 6)), max_new_tokens=4, top_k=1)

    assert calls[0] == (6, True), "first call must prefill the whole prompt"
    assert all(length == 1 for length, _ in calls[1:]), "decode steps must feed one token"
    assert all(has_cache for _, has_cache in calls), "every call must use the cache"


def test_generate_falls_back_when_exceeding_block_size():
    """Prompt + generation longer than block_size falls back to the full-context path."""
    model = _build()  # block_size = 32
    prompt = torch.randint(0, 128, (1, 30))
    out = model.generate(prompt, max_new_tokens=5, top_k=1)
    assert out.shape == (1, 35)


def test_training_with_cache_is_rejected():
    model = _build()
    caches = model.init_kv_caches(batch_size=1, max_seq_len=32)
    idx = torch.randint(0, 128, (1, 4))
    with pytest.raises(ValueError):
        model(idx, torch.randint(0, 128, (1, 4)), caches=caches)


def test_cache_context_overflow_is_rejected():
    model = _build()  # block_size = 32
    caches = model.init_kv_caches(batch_size=1, max_seq_len=32)
    model(torch.randint(0, 128, (1, 20)), caches=caches)
    with pytest.raises(AssertionError):
        model(torch.randint(0, 128, (1, 20)), caches=caches)
