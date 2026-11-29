# ADR-005: A CPU runner for gpt-oss before the Metal kernels

Date: 2026-11-15
Status: Accepted

## Context

The Metal kernels need the Metal compiler of full Xcode, and Xcode is blocked on the Apple Account of the owner. Without kernels, `macinfer generate` cannot produce text, and no host part has run on real weights: the decode plan (ADR-004), the expert store, the KV cache and the RoPE tables.

The design document does not plan a CPU path. Its references are transformers (one layer on the Mac, the full model from a cloud run) and NumPy for the kernel tests.

## Decision

1. `src/cpu/` holds the math of the forward pass on the CPU: BF16 and MXFP4 matrix-vector products in NEON, RMS norm, attention with sinks and grouped KV heads, the router's top-k softmax and the clamped SwiGLU. Weights stay in their checkpoint formats and are decoded while they are read.
2. `CpuRunner` walks the decode plan step by step, as the GPU runner will, and runs each step with that math. It uses the GPU runner's memory: `WeightStore`, `ExpertStore` with prefetch, and `KvCache` in float32.
3. It reads one token per pass, so it needs only the decode plan. Prefill is a loop of decode steps.
4. `macinfer generate --cpu` uses it. The GPU stays the default.
5. Tests compare each CPU operation with a plain double-precision loop. The runner must match transformers' `GptOssDecoderLayer` on real weights for layers 0 and 1, which is the design document's one-layer gate. A tiny expert cache must give the same logits as all experts in RAM, bit for bit.

## Alternatives Considered

- Wait for Xcode. Then the host code meets real weights only together with the first kernels. A wrong result then has two possible causes instead of one.
- Runtime compilation of the kernels with `newLibrary(source:)`, which works without Xcode. The owner rejected it on 2026-11-15.
- A CPU path through llama.cpp or MLX. That tests their code, not this engine's plan, expert store and KV cache.
- Batched prefill on the CPU (all prompt tokens in one pass). It is faster, but it needs a prefill plan and causal attention inside the pass. The GPU prefill (milestone 7) will need that plan anyway, so the CPU runner waits for it.

## Consequences

- `macinfer generate --cpu` produces text on the 16 GB M1 Pro. The experts that do not fit in memory stream from the SSD, as on the target Mac.
- The kernel tests will have a C++ reference with the engine's own memory layout.
- The CPU runner is slow. A decode step reads 3.7 GB of weights through CPU code.

Measured on 2026-11-15 on the M1 Pro, with the real weights:

| Check | Result |
| --- | --- |
| Layers 0 and 1 against transformers, 160 tokens | Worst cosine similarity 0.999999999998, largest difference 0.00046 on values up to 141, the same experts for every token |
| "What is the capital of France?" | "The capital of France is Paris." |
| CPU math | BF16 matvec 116 GB/s, MXFP4 matvec 32 GB/s |
| 32-token prompt, 256 new tokens, 4 GB expert cache (39% of the experts), no prefetch | Prefill 6.6 tokens/s, decode 6.5 tokens/s: 83 ms of compute and 70 ms of expert wait per token |
| The same question with and without prefetch | Decode 4.7 and 6.8 tokens/s |

Prefetch made decode slower. It read 8 guesses per layer, and the reads that a step needed waited behind them in the reader's queue: the expert wait was 4 times the SSD time of the needed reads. ADR-006 fixes this: demand reads now go first, and the runner guesses 4 experts per layer. Decode is now 8.1 tokens/s on this run, against 6.5 without prefetch.
- ADR-007 replaces the MXFP4 kernel and makes one token's expert math 1.9 times faster, from 48 to 26 ms. Decode stays near 7.8 tokens/s, because the SSD is now the limit.
- Its first run found two expert store faults. Prefetch took every slot in a small pool, and a quota made a read fail. Both are fixed (commit 0bc663a).
