# ADR-069: Inkling-2-Mini decodes on the GPU with kernels of its own

Date: 2026-11-27
Status: Accepted

## Context

The CPU reference of Inkling-2-Mini matches transformers (ADR-067), and the repack writes one record per expert (ADR-068). On 2026-11-27 the owner approved the plan for the GPU runner. Its first step is decode on the GPU with one slot size, a gate against the CPU reference, and a benchmark. The owner also set a rule for the code: each model keeps its own code. Copies of code are fine. Work on Inkling must not change code that DeepSeek-V4 runs, because each such change forces new measurements of DeepSeek.

Inkling-2-Mini needs steps that no earlier model has. It has no RoPE. Its attention has a relative-position bias, length limits on the heads, a sink and a sigmoid output gate. Short convolutions run on the keys, the values and the two layer outputs. The block residuals mix the sums of earlier blocks. Layers 6 to 17 run three times, and the later passes mix in messages. The experts are NVFP4 or MXFP8, with a softcapped SwiGLU (ADR-066).

## Decision

1. Inkling has 14 kernels of its own in `src/kernels/inkling2_*.h`, with its own parameter header `inkling2_params.h`. They include copies of the BF16 matrix-vector product, the RMS norm, the router and the decode helpers. No Inkling kernel is shared with another model. The runner uses the shared host code of `metal/` and `experts/` without changes.
2. Decode keeps the activations in float32, as the CPU reference does. The NVFP4 kernel multiplies E2M1 codes by an E4M3 scale per 16 values, and the expert's factor multiplies the sum of the row (ADR-066). The MXFP8 kernel multiplies E4M3 values by an E8M0 scale per 32 values. Both read the expert's record in a slot of the pool.
3. A token runs as 49 command buffers: one per layer run, and one more for the head. Between two of them, the CPU acquires the 8 experts of the run. The CPU encodes the next command buffer ahead, behind a gate, and sends empty kernels during the expert reads, as the DeepSeek-V4 runner does (ADR-051).
4. A window run keeps its keys and values in a ring of `sliding_window` rows. A global run keeps one row per position up to `max_context`. The kernel of the length limits writes the keys and values straight into their cache row.
5. The kernels keep the CPU's order where that is cheap. The expert sum multiplies each expert's output by its routing weight while it adds the experts in the order of their ids. The norms compute `(x * scale) * weight`. The softmaxes, sigmoids and softcaps use the precise `exp` and `tanh`.
6. The runner decodes some small BF16 tensors to float32 at load: the scales of the length limits, the relative profiles and the convolution weights.
7. This step has no prefetch, no memory watch, no cache bonus and no prompt passes. They come in later steps of the plan, each with a benchmark.

## Alternatives Considered

- Reuse `v4_route`, `v4_expert_sum` and the shared `matvec_bf16` and `rms_norm`. They compute the same values today. But then a later speed change for DeepSeek can move Inkling's results, and the other way round.
- Multiply the routing weight in the SwiGLU, as the DeepSeek-V4 runner does. The CPU reference multiplies each expert's output by its weight in the sum, so the sum kernel does the same.
- A separate kernel for a table of the relative bias, [heads][extent]. Instead, the attention kernel computes the bias of each key from `rel_dim` products: 16 multiply-adds per score, and one dispatch less.
- Decode the NaN codes of E4M3 in `inkling2_e4m3x4_scaled`. Its half-precision trick turns 0x7F into 480 instead. The release has no NaN code: none of its 4.08 billion MXFP8 values and none of its 1.27 billion NVFP4 scales.

## Consequences

Measured on 2026-11-27 on the M5 Pro with macOS 27.2.1 and Xcode 27.3 beta 2, release build:

- On the small model, a 20-token prompt and 5 steps one token per pass: the GPU's logits are within 3.4e-5 of the CPU reference and 8.3e-5 of transformers. The CPU reference itself is 7.9e-5 from transformers. A cache of 8 slots and the encoding without the gate give the same bits.
- On the real weights, 8 tokens of real text: the lowest cosine against the CPU reference is 1 - 2.1e-12, and the largest row error is 1.6e-6. The top token is the same at all 8 positions. The GPU took 0.60 s with a cold cache, and the CPU reference 12.9 s.
- The fixed weights take 2.29 GB on the GPU. The caches and work buffers take 0.35 GB at a context of 129 positions.

`bench_inkling2_decode`, a 64-token prompt and then 64 greedy tokens:

| Expert cache | Missed | SSD reads per token | Decode |
| --- | --- | --- | --- |
| 4 GB, 486 slots | 24.7% | 473 MB | 12.7 to 13.4 tokens/s in 3 of 4 runs |
| Automatic, 14.27 GB, 1,735 slots | 1.9% | 35 MB | 3.2 to 24.9 tokens/s |

- With the 4 GB cache, the expert reads take 42 ms of a 75 ms token. Without prefetch, the reads do not overlap the GPU's work. One run gave 8.0 tokens/s right after a run with heavy swapping.
- With the automatic cache, the GPU's launches took 4 to 275 ms per token. During these runs macOS had 10.0 of 11.3 GB of swap in use. The cache takes memory that other apps need, and each launch waits for macOS. The DeepSeek-V4 runner gives cache blocks back in this case (ADR-056). The Inkling runner needs the same before the automatic cache can be the default of a chat.
- In the best run, 24.9 tokens/s, the GPU was busy for 26 ms of a 40 ms token. It was idle for 14 ms between the 49 command buffers: 7.3 ms of launches, 2.4 ms of CPU wake-ups, and 4.2 ms of hand-offs. A token reads about 5.4 GB from RAM, which takes 19 ms at 288 GB/s. So the busy time is at 72% of the RAM limit.
- With the empty kernels on and off, the runs showed no difference above the noise. They stay on, as in the DeepSeek-V4 runner.
- The decode kernels use only Metal features that the M1 Pro has. The M1 Pro was not measured.
- Next in the plan is text to text: the tokenizer and the chat format. Then come two slot sizes in a cache of Inkling's own, prefetch and the memory watch. Prompt passes come last, and their kernels need the owner's approval.
