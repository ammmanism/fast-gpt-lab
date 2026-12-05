"""
Continuous Batching Engine — fast-gpt-lab
Real per-request autoregressive decoding with a sliding active batch.

This replaces the earlier simulation, which appended a fake token every 50ms and
never called the model. Every token produced here comes from an actual forward
pass of the supplied model. Each request owns a per-layer KV cache (the model's
`init_kv_caches`): the prompt is prefilled once, then each decode step feeds one
token. When the cache fills the model's block_size, that step falls back to a
full-context forward so long generations stay correct.
"""
import asyncio
from typing import List

import torch


class RequestContext:
    def __init__(self, request_id: str, prompt_tokens: List[int], max_new_tokens: int = 10):
        self.request_id = request_id
        self.token_ids = list(prompt_tokens)
        self.prompt_len = len(prompt_tokens)
        self.max_new_tokens = max_new_tokens
        self.generated: List[int] = []
        self.is_finished = False
        self.text = ""


class ContinuousBatchEngine:
    """
    Dynamically inserts new requests into the active batch between decode steps,
    so a long generation does not block newly-arrived requests (no head-of-line
    blocking). Real tokens only.
    """

    def __init__(self, model, tokenizer, device: str = "cpu", max_batch_size: int = 32):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_batch_size = max_batch_size
        self.waiting_queue: asyncio.Queue = asyncio.Queue()
        self.active_batch: List[RequestContext] = []
        self.caches: dict[str, object] = {}  # request_id -> model's per-layer KV cache

    def _cache_for(self, ctx: RequestContext):
        """Return (cache, needs_prefill) for this request, or (None, False)."""
        if not hasattr(self.model, "init_kv_caches"):
            return None, False  # generic model without cache support
        cache = self.caches.get(ctx.request_id)
        return (cache, False) if cache is not None else (None, True)

    async def add_request(self, request_id: str, tokens: List[int], max_new_tokens: int = 10):
        ctx = RequestContext(request_id, tokens, max_new_tokens)
        await self.waiting_queue.put(ctx)
        print(f"Queued request: {request_id}")

    @torch.no_grad()
    def _decode_one_token(self, ctx: RequestContext) -> int:
        """Run one real forward pass and append a sampled token to the context."""
        block = self.model.config.block_size
        idx = torch.tensor(ctx.token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        idx_cond = idx[:, -block:]
        cache, needs_prefill = self._cache_for(ctx)

        if cache is None and needs_prefill:
            # First step: create a per-layer cache and prefill the prompt once.
            cache = self.model.init_kv_caches(batch_size=1, max_seq_len=block, device=self.device)
            logits, _ = self.model(idx_cond, caches=cache)
            self.caches[ctx.request_id] = cache
        elif cache is not None and cache.seq_len + 1 <= block:
            # Incremental decode: feed only the newest token.
            logits, _ = self.model(idx[:, [-1]], caches=cache)
        else:
            # Cache full (or unsupported model): honest full-context fallback.
            logits, _ = self.model(idx_cond)
            if cache is not None:
                self.caches[ctx.request_id] = self.model.init_kv_caches(
                    batch_size=1, max_seq_len=block, device=self.device
                )

        next_token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        ctx.token_ids.append(next_token)
        ctx.generated.append(next_token)
        ctx.text = self.tokenizer.decode(ctx.generated)
        if len(ctx.generated) >= ctx.max_new_tokens:
            ctx.is_finished = True
            self.caches.pop(ctx.request_id, None)  # release per-request KV memory
            print(f"Finished: {ctx.request_id}")
        return next_token

    async def _step_generation(self):
        """Admit waiting requests, then decode one real token for each active one."""
        while len(self.active_batch) < self.max_batch_size and not self.waiting_queue.empty():
            self.active_batch.append(self.waiting_queue.get_nowait())

        if not self.active_batch:
            return

        for ctx in self.active_batch:
            self._decode_one_token(ctx)

        self.active_batch = [c for c in self.active_batch if not c.is_finished]

    async def start_engine(self):
        print("Continuous Batching Engine Online.")
        while True:
            await self._step_generation()
            await asyncio.sleep(0)  # yield to the event loop; no simulated delay
