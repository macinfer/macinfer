# ADR-075: The attention of an Inkling-2-Mini prompt pass runs on the matrix units

Date: 2026-11-28
Status: Accepted

## Context

The prompt passes of ADR-074 ran their attention with `inkling2_attention_pass`. That kernel keeps a running softmax for each token and head on the normal ALUs. It adds each product with a reduction across a SIMD group. On the M5 Pro with a fixed 8 GB cache, skipping only that kernel showed its share of a pass:

| Prompt | Attention command buffers | The kernel alone | Share of the pass |
| --- | --- | --- | --- |
| 256 tokens | 0.18 s | 0.08 s | 4% |
| 1,024 tokens | 1.35 s | 1.02 s | 45% |
| 1,304 tokens | 1.99 s | 1.55 s | 43% |

At 1,024 tokens the kernel computes about 310 GFLOP, so it ran at about 0.3 TFLOP/s. The attention of gpt-oss's passes reaches about 4 TFLOP/s on the matrix units (ADR-036, ADR-039). The owner approved a matrix-unit kernel for Inkling on 2026-11-28, with float32 scores and half softmax weights.

## Decision

1. A new kernel, `inkling2_attention_tiled` (`kernels/inkling2_attention_tiled.h`), runs the attention of a pass. It follows `attention_prefill` of gpt-oss:
   - Each SIMD group takes 32 consecutive tokens of one query head. It walks the visible positions in tiles of 64.
   - `matmul2d` computes the scores S = Q K^T from float32 queries and keys.
   - Each score inside the extent gets its relative bias: the token's relative state times the learned profile at that distance. Then the running softmax of each row takes the tile.
   - The weights go to threadgroup memory as half, and `matmul2d` adds P V with float32 values. All sums are float32.
   - At the end, the token's sink joins the denominator, and the output gate multiplies the output.
2. The kernel reads one buffer of keys and values in position order, from a position that is a multiple of 64. So a tile never wraps:
   - A window layer first copies the keys and values that the pass sees into a staging buffer (`inkling2_stage_pass`). These are the ring's rows before the pass and the pass's own rows, with zeros for positions that the ring no longer holds. After the attention, the pass's rows go into the ring as before.
   - A global layer stores the pass's rows into its cache first and reads the cache. Its rows are a multiple of 64, and it starts at zero, so the rows of a tile past the pass are finite.
3. Each layer gets its relative profiles transposed at load, [extent][rel_dim]. So the 16 values of one distance lie in one cache line.
4. The kernel takes heads of 128 values and at most 16 relative states. `GpuRunnerOptions::prompt_tiled_attention` turns it off. For other shapes, and with `prompt_float_inputs`, the pass keeps `inkling2_attention_pass`. Decode keeps its own kernel.

## Alternatives Considered

- Half queries and keys for the scores. They failed the gate of gpt-oss, whose scores are large (ADR-036). Not tried for Inkling.
- The relative bias as a small matrix product per tile. The distances of a tile span 95 values. A table of them per SIMD group does not fit next to the weights in threadgroup memory. The bias per score reads one cache line of the transposed profiles instead.
- Reading the window layer's ring directly, as gpt-oss does. A pass can be longer than the ring. Then its rows overwrite rows that the pass still needs.

## Consequences

The runs used the M5 Pro on 2026-11-28, with Xcode 27.3 beta 2 and the release build. `bench_inkling2_decode` read the first tokens of `tests/data/inkling-2-mini/layers.safetensors` with a fixed 8 GB cache that started empty. Another project's CPU and GPU tests ran during some of these runs, so each comparison alternated the builds.

| Prompt | Attention command buffers before | After | Pass before | After |
| --- | --- | --- | --- | --- |
| 256 tokens | 0.18 s | 0.12 to 0.13 s | 1.79 s | 1.78 to 1.79 s |
| 1,024 tokens | 1.34 to 1.36 s | 0.55 to 0.56 s | 2.27 to 2.28 s | 2.09 s |
| 1,304 tokens | 1.98 to 1.99 s | 0.69 to 0.70 s | 2.98 to 3.04 s | 2.30 to 2.38 s |

- The other steps of the attention command buffers take 0.33 to 0.44 s. Without them, the kernel takes about 0.23 s of a 1,024-token pass instead of 1.02 s. Of a 1,304-token pass it takes about 0.26 s instead of 1.55 s.
- The pass gains less than the attention, because it now waits for the SSD. A 1,024-token pass reads 27.8 GB into the empty 8 GB cache, and its expert waits grew from 0.27 s to 0.87 s. The faster attention leaves less time to hide the reads of the next run's experts. With the experts in RAM, and in longer prompts, the gain is larger: the global runs' attention grows with the square of the prompt.
- The kernel matches `inkling2_attention_pass` within 9.7e-5 of an output for a window layer, with zeros where the ring has no row. For a global layer it matches within 6.8e-5 (`Inkling2PassKernels` test).
- Real weights, a 64-token prompt in one pass against decode: with half inputs the cosine is now 1 - 8.0e-4 instead of 1 - 1.21e-3. The top token and the 4 greedy tokens after it stay the same. With float inputs the pass keeps the float attention, at 1 - 1.2e-12.
- Decode keeps its speed and its tokens. The test read the prompt token by token with a fixed 6 GB cache. Three rounds in turns took 58.69, 61.80 and 65.42 ms per token before, and 58.45, 61.13 and 64.73 ms after, with the same checksum.
- The global caches now start at zero, and their rows grow to a multiple of 64.
- The small test model has heads of 16 values, so its passes keep the old kernel. The kernel test and the real-weight gates cover the new one.
