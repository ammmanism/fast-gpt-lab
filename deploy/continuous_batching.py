"""
Continuous Batching Engine — fast-gpt-lab
Real per-request autoregressive decoding with a sliding active batch.

This replaces the earlier simulation, which appended a fake token every 50ms and
never called the model. Every token produced here comes from an actual forward
pass of the supplied model. Fused cross-request KV-cache batching is a later
optimization; this implementation prioritizes correctness and honesty.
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

    async def add_request(self, request_id: str, tokens: List[int], max_new_tokens: int = 10):
        ctx = RequestContext(request_id, tokens, max_new_tokens)
        await self.waiting_queue.put(ctx)
        print(f"Queued request: {request_id}")

    @torch.no_grad()
    def _decode_one_token(self, ctx: RequestContext) -> int:
        """Run one real forward pass and append a sampled token to the context."""
        idx = torch.tensor(ctx.token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        idx_cond = idx[:, -self.model.config.block_size:]
        logits, _ = self.model(idx_cond)
        next_token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        ctx.token_ids.append(next_token)
        ctx.generated.append(next_token)
        ctx.text = self.tokenizer.decode(ctx.generated)
        if len(ctx.generated) >= ctx.max_new_tokens:
            ctx.is_finished = True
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
