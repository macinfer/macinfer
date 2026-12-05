# ADR-092: Qwen 4 decodes, chats and reads prompts on the GPU

Date: 2026-12-05
Status: Accepted

## Context

The CPU reference of ADR-091 gives correct logits, but it is slow. A decode token reads about 5.6 GB of weights. On 2026-12-05 the owner asked for chat first, then decode speed, then prompt passes. A prompt pass computes each layer for many tokens at once.

## Decision

1. The GPU runner keeps the dense weights in GPU memory. The experts stream from the SSD through the shared expert store.
2. Decode copies three methods of the other runners. The CPU encodes the next command buffer while the GPU runs. Empty kernels keep the GPU awake during expert reads (ADR-051). The CPU reads the 4 likeliest experts of the next layer early.
3. New Qwen 4 kernels remove the slow steps. The router runs on 256 threads, and the expert products are fused. The sparse attention uses 16 SIMD groups per head. The DeltaNet uses 4 threads per state column. The gated residual takes 3 dispatches.
4. A prompt pass reads up to 2,048 tokens per layer on the matrix units, as in ADR-074. The FP8 weights become half values in threadgroup memory, and each block of 128 inputs gets its scale.
5. Chat uses the release's prompt format, ported from `encoding_qwen4.py`, and its output parser. The conversation feeds only new tokens, because a DeltaNet state cannot go back.

## Alternatives Considered

- Read all 8 guessed experts. With an 8 GB cache, only 12.8 of 60 guessed reads per token were used, and the guesses delayed the real misses.
- Send empty kernels during prompt passes too. In a 512-token pass they cost 0.6 s of CPU time, more than they saved.
- Write the prompt with a Jinja template. The release ships its format as Python code only.

## Consequences

The numbers come from the M5 Pro (24 GB), macOS 27.2.1, Xcode 27.3 beta 2 and the release build.

- Decode after a short prompt, 10 GB cache: 15.1 tokens/s before the speed work, 30.0 to 30.4 tokens/s after it.
- Decode after a 2,400-token prompt: 7.1 tokens/s before the sparse attention change, 21.3 tokens/s after it.
- A 2,426-token prompt with a 6 GB cache: 125.4 s token by token, 8.7 s in passes.
- The greedy output kept its checksum (`0e01c0ec231a8081`) through all decode changes.
- Not done: in a 2,048-token pass, the layer command buffers take 2.55 s of GPU time. The 8 query heads of a key head read the same keys one by one, and a later change can share them.
