# Architecture Diagrams — fast-gpt-lab

Moved from README to keep the landing page lean. These are the full ASCII references.

## Forward Pass — Fused Kernel Paths

```
Input Tokens
     │
     ▼
┌─────────────────────────────────────────────────────┐
│  Byte-Level BPE Tokenizer  (GPT-2 regex compliant)  │
└───────────────────────┬─────────────────────────────┘
                         │
                         ▼
              ┌──────────────────┐
              │  Token Embedding │  ←── weight-tied with LM Head
              └────────┬─────────┘
                       │
           ┌───────────▼────────────┐
           │   Transformer Block ×N  │
           │                         │
           │  ┌─────────────────┐    │
           │  │  Pre-RMS Norm   │    │
           │  └────────┬────────┘    │
           │           │             │
           │  ┌────────▼────────┐    │
           │  │ RoPE Attention  │    │  ← Triton FlashAttn-v3
           │  │  (GQA-ready)    │    │    O(n) memory, online softmax
           │  └────────┬────────┘    │
           │           │             │
           │  ┌────────▼──────────┐  │
           │  │ Fused LN + Res Add│  │  ← Triton kernel (1 pass)
           │  └────────┬──────────┘  │
           │           │             │
           │  ┌────────▼────────┐    │
           │  │ Fused SwiGLU FFN│    │  ← Triton kernel (no RTT)
           │  └────────┬────────┘    │
           │           │             │
           │  ┌────────▼──────────┐  │
           │  │ Fused LN + Res Add│  │
           │  └────────┬──────────┘  │
           └───────────┼─────────────┘
                       │  ×N layers
                       ▼
              ┌──────────────────┐
              │    LM Head       │  ← tied weights → no param overhead
              └──────────────────┘
                       │
                       ▼
                Logits / KVCache
```

## Continuous Batching — Inference Gateway

```
  Clients (HTTP/SSE)
  ┌────┐ ┌────┐ ┌────┐ ┌────┐
  │ C1 │ │ C2 │ │ C3 │ │ C4 │  ...concurrent requests
  └──┬─┘ └──┬─┘ └──┬─┘ └──┬─┘
     │       │       │       │
     └───────┴───────┴───────┘
                   │
                   ▼
      ┌─────────────────────────┐
      │   Async Request Queue   │  ← asyncio + priority scheduling
      │   (continuous batching) │
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │   Dynamic Batch Packer  │  ← groups sequences by length
      │   (max hardware occ.)   │    avoids padding waste
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │    KVCache Pool         │  ← O(1) decode per step
      │    (stateful per seq)   │
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │   INT8/FP8 GPT Model    │  ← quantized weights, BF16 compute
      └────────────┬────────────┘
                   │
           SSE token streams
      ┌────┐ ┌────┐ ┌────┐ ┌────┐
      │ C1 │ │ C2 │ │ C3 │ │ C4 │
      └────┘ └────┘ └────┘ └────┘
```