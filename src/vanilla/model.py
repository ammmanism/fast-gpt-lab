"""
Vanilla GPT Model — fast-gpt-lab
Paper-to-code implementation that is both readable AND fast.
Uses torch.nn.functional.scaled_dot_product_attention (FlashAttention backend).
"""
import math
from typing import Any, cast

import torch
import torch.nn as nn
from torch.nn import functional as F

from .cache import KVCache
from .config import GPTConfig

try:
    from src.kernels.fused_layernorm import fused_layer_norm
    from src.kernels.rotary import apply_rotary_emb, precompute_rope_freqs
    from src.kernels.swiglu import fused_swiglu

    _HAS_FUSED_KERNELS = True
except Exception:  # pragma: no cover - optional acceleration
    # Fallback sentinels: every call site guards with _HAS_FUSED_KERNELS.
    fused_layer_norm = fused_swiglu = apply_rotary_emb = precompute_rope_freqs = None  # type: ignore[assignment]
    _HAS_FUSED_KERNELS = False

# ─── KV cache plumbing ────────────────────────────────────────────────────────

class KVCacheStack:
    """
    Per-layer stack of :class:`KVCache` objects — one cache per transformer block.

    A single :class:`KVCache` holds one attention layer's keys/values, so a model
    with ``n_layer`` blocks needs ``n_layer`` of them.
    """

    def __init__(self, layers: list[KVCache]):
        if len(layers) == 0:
            raise ValueError("KVCacheStack requires at least one layer cache")
        self.layers = list(layers)

    @property
    def seq_len(self) -> int:
        """Number of tokens currently held by the cache."""
        return self.layers[0].seq_len

    def reset(self) -> None:
        """Drop all cached state so the stack can be reused for a new sequence."""
        for layer in self.layers:
            layer.reset()

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, index: int) -> KVCache:
        return self.layers[index]


def _attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos_offset: int,
    dropout_p: float,
) -> torch.Tensor:
    """
    Causal attention where queries sit at absolute positions
    ``[pos_offset, pos_offset + q_len)`` and keys cover ``[0, k_len)``.

    With a KV cache ``k_len > q_len``, so ``is_causal=True`` is invalid: PyTorch
    aligns a causal mask to the *top-left*, which would let a decode step
    (``q_len == 1``) attend to key 0 only.
    """
    q_len = q.size(2)
    k_len = k.size(2)
    if q_len == 1:
        # Single decode step: every cached key is a causal predecessor.
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=False)
    if q_len == k_len:
        # Full prefill: top-left aligned causal mask == is_causal=True.
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
    # Chunked prefill: bottom-right aligned causal mask.
    q_pos = torch.arange(pos_offset, pos_offset + q_len, device=q.device).unsqueeze(1)
    k_pos = torch.arange(k_len, device=q.device).unsqueeze(0)
    mask = k_pos <= q_pos
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)


# ─── Attention ────────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.
    Delegates to PyTorch's SDPA which routes to FlashAttention-v2/v3 on CUDA.
    
    Memory: O(N) with FlashAttention vs O(N²) naive — critical for long context.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, (
            f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})"
        )
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout_p = config.attention_dropout
        self.use_rope = getattr(config, "use_rope", False)

        # Fused QKV projection — single matmul for 3x throughput
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        cache: KVCache | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        B, T, C = x.shape  # batch, seq_len, n_embd

        # ── QKV projection (fused) ─────────────────────────────────────────────
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # Reshape to (B, n_head, T, head_dim) for SDPA
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # ── Apply RoPE if enabled ───────────────────────────────────────────────
        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q, k = apply_rotary_emb(q, k, rope_cos, rope_sin)

        # ── Scaled Dot-Product Attention (FlashAttention backend) ─────────────
        dp = self.dropout_p if self.training else 0.0
        if cache is not None:
            # Inference-only path: cached K/V are detached (no autograd graph).
            k_all, v_all = cache.update(k.detach(), v.detach(), pos_offset)
            y = _attend(q, k_all, v_all, pos_offset, dp)
        else:
            y = _attend(q, k, v, pos_offset, dp)

        # ── Re-assemble heads ─────────────────────────────────────────────────
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y))


# ─── Feed-Forward Network ─────────────────────────────────────────────────────

class SwiGLU(nn.Module):
    """
    SwiGLU FFN: FFN_{SwiGLU}(x, W, V, W₂) = (Swish(xW) ⊙ xV)W₂
    Reference: Noam Shazeer, "GLU Variants Improve Transformer" (2020)
    
    Key property: gating selectively activates neurons → better gradient flow
    than GELU for large models. Used in LLaMA, PaLM, Mistral, Gemma.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        # ⚠️  Must scale hidden_dim by 2/3 to keep param count ≈ 4x GELU MLP
        hidden_dim = int(config.mlp_ratio * config.n_embd * 2 / 3)
        # Round to nearest multiple of 64 for tensor core efficiency
        hidden_dim = 64 * math.ceil(hidden_dim / 64)

        self.gate_proj = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.up_proj   = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.down_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.drop = nn.Dropout(config.dropout)
        self.use_triton = getattr(config, "use_triton_kernels", False) and _HAS_FUSED_KERNELS

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton:
            h = fused_swiglu(
                x.reshape(-1, x.size(-1)),
                self.gate_proj.weight.t(),
                self.up_proj.weight.t(),
            ).reshape(*x.shape[:-1], -1)
            return self.drop(self.down_proj(h))
        # SiLU(gate) ⊙ up — the "gated" part that makes SwiGLU special
        return self.drop(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class GELU_MLP(nn.Module):
    """Standard GPT-2 MLP with GELU — baseline comparison."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden_dim = int(config.mlp_ratio * config.n_embd)
        self.fc   = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x), approximate="tanh")))


def build_mlp(config: GPTConfig) -> nn.Module:
    if config.mlp_variant == "swiglu":
        return SwiGLU(config)
    elif config.mlp_variant == "gelu":
        return GELU_MLP(config)
    else:
        raise ValueError(f"Unknown mlp_variant: {config.mlp_variant!r}")


# ─── Transformer Block ────────────────────────────────────────────────────────

class Block(nn.Module):
    """
    Pre-norm Transformer Block.
    Uses LayerNorm before attention/FFN (unlike original 'post-norm' GPT).
    Pre-norm dramatically improves training stability at scale.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp  = build_mlp(config)
        self.use_triton = getattr(config, "use_triton_kernels", False) and _HAS_FUSED_KERNELS

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        cache: KVCache | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        if self.use_triton:
            x = x + self.attn(
                fused_layer_norm(x, self.ln_1.weight, self.ln_1.bias), rope_cos, rope_sin, cache, pos_offset
            )
            x = x + self.mlp(fused_layer_norm(x, self.ln_2.weight, self.ln_2.bias))
            return x
        x = x + self.attn(self.ln_1(x), rope_cos, rope_sin, cache, pos_offset)  # residual + pre-norm attention
        x = x + self.mlp(self.ln_2(x))    # residual + pre-norm FFN
        return x


# ─── Full GPT Model ──────────────────────────────────────────────────────────

class GPT(nn.Module):
    """
    GPT Language Model — fast-gpt-lab implementation.
    
    Design decisions vs GPT-2 reference:
    ✓ Pre-norm (not post-norm) → better gradient flow
    ✓ Weight tying: wte.weight == lm_head.weight → -30M params free
    ✓ SwiGLU MLP by default → +2-3% accuracy on downstream tasks
    ✓ No bias in attention/FFN → matches GPT-NeoX & LLaMA convention
    ✓ sdpa() backend → FlashAttention-v2/v3 on CUDA automatically
    """

    # Registered via register_buffer() in __init__ (use_rope=True only).
    # Class-level annotations give mypy the declared type (Module.__getattr__ is too loose).
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        transformer_dict = {
            "wte":  nn.Embedding(config.vocab_size, config.n_embd),  # token embeddings
            "drop": nn.Dropout(config.dropout),
            "h":    nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            "ln_f": nn.LayerNorm(config.n_embd, bias=config.bias),
        }
        # Only create learned positional embeddings if NOT using RoPE
        if not getattr(config, "use_rope", False):
            transformer_dict["wpe"] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(transformer_dict)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # ── Weight tying ──────────────────────────────────────────────────────
        self.transformer["wte"].weight = self.lm_head.weight

        # ── Precompute RoPE frequencies if enabled ─────────────────────────────
        if getattr(config, "use_rope", False):
            if precompute_rope_freqs is None:
                raise RuntimeError("use_rope=True requires src.kernels.rotary (Triton or reference path)")
            cos, sin = precompute_rope_freqs(
                head_dim=config.n_embd // config.n_head,
                seq_len=config.block_size,
                device="cpu",  # will be moved to device in forward
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        # ── Weight initialisation ─────────────────────────────────────────────
        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith(("c_proj.weight", "down_proj.weight")):
                std = config.init_std / math.sqrt(2 * config.n_layer)
                nn.init.normal_(param, mean=0.0, std=std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def forward(
        self,
        idx: torch.Tensor,                      # (B, T) token indices
        targets: torch.Tensor | None = None,    # (B, T) shifted targets for LM loss
        caches: KVCacheStack | list[KVCache] | None = None,  # optional per-layer KV cache
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass.  When ``caches`` is given, ``idx`` holds only the *new*
        tokens and the cached prefix is reused (inference only).
        """
        B, T = idx.shape
        if targets is not None and caches is not None:
            raise ValueError("training with a KV cache is not supported (inference only)")
        stack = self._as_cache_stack(caches)
        pos_offset = stack.seq_len if stack is not None else 0
        assert pos_offset + T <= self.config.block_size, (
            f"Total sequence length {pos_offset + T} > block_size {self.config.block_size}"
        )
        device = idx.device
        use_rope = getattr(self.config, "use_rope", False)

        # ── Forward pass ──────────────────────────────────────────────────────
        tok_emb = self.transformer["wte"](idx)          # (B, T, n_embd)

        rope_cos: torch.Tensor | None
        rope_sin: torch.Tensor | None
        if use_rope:
            # RoPE: no learned positional embeddings; positions handled in attention
            x = self.transformer["drop"](tok_emb)
            rope_cos = self.rope_cos[pos_offset:pos_offset + T].to(device)
            rope_sin = self.rope_sin[pos_offset:pos_offset + T].to(device)
        else:
            # Learned absolute positional embeddings (GPT-2 style)
            pos = torch.arange(pos_offset, pos_offset + T, device=device)
            pos_emb = self.transformer["wpe"](pos)      # (T, n_embd) → broadcast
            x = self.transformer["drop"](tok_emb + pos_emb)
            rope_cos = rope_sin = None

        blocks = cast(nn.ModuleList, self.transformer["h"])
        for i, block in enumerate(blocks):
            layer_cache = stack[i] if stack is not None else None
            x = block(x, rope_cos, rope_sin, layer_cache, pos_offset)

        x = self.transformer["ln_f"](x)

        if targets is not None:
            # Training — compute cross-entropy over all positions
            logits = self.lm_head(x)                    # (B, T, vocab)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            # Inference — only decode the last token (efficiency)
            logits = self.lm_head(x[:, [-1], :])       # (B, 1, vocab)
            loss = None

        return logits, loss

    @staticmethod
    def _as_cache_stack(caches: KVCacheStack | list[KVCache] | None) -> KVCacheStack | None:
        """Normalise the ``caches`` argument to a :class:`KVCacheStack` (or None)."""
        if caches is None:
            return None
        if isinstance(caches, KVCacheStack):
            return caches
        return KVCacheStack(caches)

    def init_kv_caches(
        self,
        batch_size: int,
        max_seq_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCacheStack:
        """
        Allocate a per-layer KV cache for inference.  ``max_seq_len`` defaults to
        ``config.block_size``; device and dtype default to the model's.
        """
        if max_seq_len is None:
            max_seq_len = self.config.block_size
        if device is None:
            device = self.lm_head.weight.device
        if dtype is None:
            dtype = self.lm_head.weight.dtype
        device = torch.device(device)  # accept plain strings too
        head_dim = self.config.n_embd // self.config.n_head
        layers = [KVCache.create(batch_size, max_seq_len, self.config.n_head, head_dim, dtype, device)
                  for _ in range(self.config.n_layer)]
        return KVCacheStack(layers)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Auto-regressive generation with temperature + top-k + nucleus sampling.

        Args:
            idx:            (B, T) seed token indices
            max_new_tokens: number of tokens to generate
            temperature:    >1 = more random, <1 = more deterministic
            top_k:          keep only k highest logit tokens
            top_p:          nucleus — keep tokens covering top p probability mass
            use_cache:      reuse a KV cache across decode steps.  Falls back to
                            the full-context path when prompt + generation would
                            exceed ``config.block_size``.
        """
        if max_new_tokens <= 0:
            return idx
        if use_cache and idx.size(1) + max_new_tokens <= self.config.block_size:
            return self._generate_cached(idx, max_new_tokens, temperature, top_k, top_p)

        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            idx_next = self._sample_next_token(logits, temperature, top_k, top_p)
            idx = torch.cat([idx, idx_next], dim=1)

        return idx

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
    ) -> torch.Tensor:
        """Sample one next token from (B, 1, vocab) logits → (B, 1) token ids."""
        logits = logits[:, -1, :] / temperature     # (B, vocab)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        if top_p is not None:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            # Remove tokens beyond nucleus
            sorted_idx_to_remove = cum_probs - probs > top_p
            sorted_logits[sorted_idx_to_remove] = float("-inf")
            logits = torch.scatter(logits, 1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _generate_cached(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
    ) -> torch.Tensor:
        """Decode with a KV cache: prefill the prompt once, then feed one token per step."""
        caches = self.init_kv_caches(
            batch_size=idx.size(0),
            max_seq_len=self.config.block_size,
            device=idx.device,
        )
        logits, _ = self(idx, caches=caches)                   # prefill
        next_token = self._sample_next_token(logits, temperature, top_k, top_p)
        out = torch.cat([idx, next_token], dim=1)

        for _ in range(max_new_tokens - 1):
            logits, _ = self(next_token, caches=caches)         # 1-token decode step
            next_token = self._sample_next_token(logits, temperature, top_k, top_p)
            out = torch.cat([out, next_token], dim=1)

        return out

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def __repr__(self) -> str:
        p = self.count_parameters()
        return (
            f"GPT({self.config!r})\n"
            f"  Total params:     {p['total']/1e6:.2f}M\n"
            f"  Trainable params: {p['trainable']/1e6:.2f}M"
        )
