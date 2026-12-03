"""
FastAPI Inference Gateway — fast-gpt-lab
Serves real autoregressive token generation over Server-Sent Events (SSE).

There are no simulated or hardcoded responses here. Every token streamed by this
service is produced by the model in `MODEL_STATE`. If no trained checkpoint is
provided (via the FAST_GPT_CHECKPOINT environment variable), the server honestly
serves an untrained model and logs that fact instead of pretending otherwise.
"""
import os

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.vanilla.config import GPTConfig
from src.vanilla.model import GPT

app = FastAPI(title="FastGPT-Lab Inference Gateway", version="1.1.0")


class GenerationRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int | None = None
    top_p: float | None = 0.95


# Global model state (managed by a dedicated worker pool in production).
MODEL_STATE = {}


def _load_model(checkpoint: str | None) -> GPT:
    """Build a GPT-2 small model, loading weights from `checkpoint` if given."""
    cfg = GPTConfig.gpt2_small()
    model = GPT(cfg)
    if checkpoint and os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model_state", state))
        print(f"Loaded weights from {checkpoint}")
    else:
        print(
            "WARNING: no checkpoint found (set FAST_GPT_CHECKPOINT) — "
            "serving UNTRAINED random weights. Output will be incoherent."
        )
    model.eval()
    if torch.cuda.is_available():
        model = model.half().cuda()
    return model


@app.on_event("startup")
def load_model() -> None:
    import tiktoken

    MODEL_STATE["model"] = _load_model(os.environ.get("FAST_GPT_CHECKPOINT"))
    MODEL_STATE["tokenizer"] = tiktoken.get_encoding("gpt2")
    MODEL_STATE["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    print("Model loaded and ready.")


@torch.no_grad()
def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> torch.Tensor:
    """Apply temperature, top-k and nucleus filtering, then sample one token."""
    logits = logits[:, -1, :] / max(temperature, 1e-8)

    if top_k is not None:
        k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, k)
        logits[logits < v[:, [-1]]] = float("-inf")

    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        keep = cum_probs - probs <= top_p
        sorted_logits[~keep] = float("-inf")
        logits = torch.scatter(logits, 1, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
async def token_stream_generator(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
):
    """Yield real generated tokens one at a time as SSE `data:` frames."""
    model = MODEL_STATE["model"]
    tokenizer = MODEL_STATE["tokenizer"]
    device = MODEL_STATE["device"]

    tokens = tokenizer.encode(prompt)
    idx = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:]
        logits, _ = model(idx_cond)
        idx_next = _sample_next_token(logits, temperature, top_k, top_p)
        idx = torch.cat([idx, idx_next], dim=1)
        yield f"data: {tokenizer.decode([idx_next.item()])}\n\n"


@app.post("/v1/completions/stream")
async def stream_completions(req: GenerationRequest):
    if not MODEL_STATE.get("model"):
        raise HTTPException(status_code=503, detail="Model is currently loading.")

    return StreamingResponse(
        token_stream_generator(
            req.prompt,
            req.max_new_tokens,
            req.temperature,
            req.top_k,
            req.top_p,
        ),
        media_type="text/event-stream",
    )


@app.get("/health")
async def health_check():
    return {"status": "healthy", "engine": "FastGPT-Lab Kernel"}
