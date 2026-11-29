# ADR-079: The decode attention of Inkling-2-Mini splits over the positions

Date: 2026-11-28
Status: Accepted

## Context

ADR-077 found that Inkling-2-Mini decodes more slowly as the context grows. With a fixed 8 GB cache, decode fell from 12.7 tokens/s at 11.8K positions to 8.3 at 31.2K. The 8 global runs read only about 4 ms more per token over that range, so most of the 42 ms went elsewhere.

`bench_inkling2_decode` got two options to find it. `--prompt-file` reads a long prompt through the tokenizer, and `--time-attention` writes Metal 4 timestamps (an `MTL4::CounterHeap`) around the attention kernel of each layer run. The runs below used the M5 Pro with Xcode 27.3 beta 2 (27C5035i) and the release build. They had a fixed 8 GB cache and a prompt from `docs/design.md` and the ADRs:

| Prompt | Decode | Wall per token | Global attention kernel (8 runs) | Window attention kernel (40 runs) | Other GPU work |
| --- | --- | --- | --- | --- | --- |
| 2,048 | 16.78 tokens/s | 59.5 ms | 4.4 ms | 11.1 ms | 26.2 ms |
| 8,192 | 14.55 tokens/s | 68.6 ms | 16.7 ms | 11.0 ms | 24.5 ms |
| 16,384 | 10.98 tokens/s | 91.0 ms | 34.5 ms | 11.3 ms | 28.3 ms |
| 24,576 | 8.99 tokens/s | 111.1 ms | 52.2 ms | 11.3 ms | 28.8 ms |
| 31,232 | 8.32 tokens/s | 120.2 ms | 64.5 ms | 11.1 ms | 26.8 ms |

The kernel `inkling2_attention` cost about 0.26 µs per position in every layer run, at every depth. From 2K to 31.2K a token got 60.7 ms longer, and the global attention kernel alone got 60.2 ms longer. A global run at 31.2K read its 256 MB in 8.06 ms, at about 32 GB/s. The calibration kernel of ADR-001 reads 288 GB/s.

The cause is the shape of the kernel. It gives one threadgroup to each of the 24 query heads, so only 192 SIMD groups run on 20 GPU cores. Each SIMD group walks every eighth position, one at a time. Each step waits for its key and value reads: about 2 µs per step. The three query heads that share a key head also read its rows three times. The owner approved a split kernel on 2026-11-28.

## Decision

1. Two new kernels, in `kernels/inkling2_attention_split.h`, compute what `inkling2_attention` computes:
   - `inkling2_attention_split` gives a threadgroup one key head and one chunk of positions. The threadgroup computes all query heads that share the key head, so it reads each key and value row once. Each SIMD group loads the rows of 4 consecutive positions before it uses them, so that several reads are in flight. The threadgroup writes a partial result for each query head and chunk. The partial result is the largest score, the sum of the exponentials, and the 128 weighted sums of the values.
   - `inkling2_attention_merge` joins the partial results of the chunks with the sink, as the end of `inkling2_attention` joins its SIMD groups. Then it applies the output gate.
2. Lane l holds the values 4l to 4l + 3 of a head, so the kernels take heads of 128 values. The scaling multiplies the query once. The relative bias joins the lane's part of the dot product, from the transposed profiles of ADR-075, so one `simd_sum` gives a score. All sums are float32.
3. The runner gives each key head at most `kAttentionChunks` (16) chunks. A chunk holds a multiple of 32 positions. So a window run of 1,024 positions gets 16 chunks of 64 positions, and a dispatch has 128 threadgroups. The partial results take 24 heads times 16 chunks times 132 floats: 203 KB.
4. `GpuRunnerOptions::split_attention` (on by default) turns the split on, and `attention_chunks` sets the chunks. The runner keeps `inkling2_attention` for other shapes: heads of other sizes, more than 32 relative states, or more than 4 query heads per key head. The small test model has heads of 16 values, so it keeps the current kernel.
5. The bench keeps its measurement options: `--prompt-file`, `--time-attention`, `--no-split-attention` and `--attention-chunks`. The runner's timestamps and the GPU time of each command buffer are in `DecodeProfile`. They are off by default.

## Alternatives Considered

- Unroll the current kernel without a split. It keeps 24 threadgroups, so each core still has few SIMD groups. The three query heads of a key head also still read its rows three times.
- Store the keys and values in half precision. That halves the bytes again, but it changes the numbers, the cache format, the tiled prompt kernel and the state copies. The split alone reaches about 90% of the RAM's speed.
- One kernel, where the last threadgroup of a head merges the chunks after an atomic count. It saves one dispatch per run, but the merge is small, and two kernels are easier to test.
- One lane per position instead of one lane per 4 values. It needs no `simd_sum`, but each load then touches 32 rows, and the kernel already reaches the RAM's speed.

## Consequences

The runs used the same Mac, Xcode and prompt as the table above, with one binary. Each depth ran the current kernel (`--no-split-attention`) and the split kernels in turns.

| Prompt | Decode before | After | Global attention kernel before | After | Window attention kernel before | After |
| --- | --- | --- | --- | --- | --- | --- |
| 2,048 | 17.23 tokens/s | 22.15 tokens/s | 4.30 ms | 0.66 ms | 11.03 ms | 2.19 ms |
| 8,192 | 14.59 tokens/s | 21.93 tokens/s | 16.72 ms | 2.23 ms | 11.04 ms | 2.19 ms |
| 16,384 | 11.57 tokens/s | 20.55 tokens/s | 33.50 ms | 4.25 ms | 11.09 ms | 2.20 ms |
| 24,576 | 9.75 tokens/s | 19.85 tokens/s | 49.92 ms | 6.19 ms | 11.05 ms | 2.19 ms |
| 31,232 | 8.52 tokens/s | 19.02 tokens/s | 63.23 ms | 7.78 ms | 11.05 ms | 2.18 ms |

The kernel times are per decoded token. A 64-token prompt of `tests/data/inkling-2-mini/layers.safetensors` with a fixed 6 GB cache, as in ADR-076, ran three rounds in turns. It decoded 24.61 to 24.63 tokens/s before and 25.18 to 25.23 after.

- The checksums of the 64 generated ids are the same with both kernels at every depth and in every round.
- Decode is 1.29 times as fast at 2K positions and 2.23 times as fast at 31.2K. A token at 31.2K takes 52.6 ms instead of 117.4 ms.
- A global run at 31.2K now reads its 256 MB in about 0.97 ms: about 264 GB/s, 92% of the calibration figure. A window run takes about 55 µs instead of 0.28 ms.
- The decode speed now falls only a little with the depth. It goes from 22.2 tokens/s at 2K to 19.0 at 31.2K, against 17.2 to 8.5 before. The rest of the token is the experts, the projections and the waits for the SSD.
- With 8, 16 or 32 chunks per key head, the kernel times are the same within 1%. Only the window runs with 32 chunks are slower: 2.40 ms against 2.21 ms per token. So the default is 16.
- `Inkling2DecodeAttention` (4 tests) compares both kernels with a double-precision sum on random data. It covers a window ring before and after it wraps, and global caches of 1 to 33,000 positions. It also covers keys inside and past the relative extent, and chunks of 1 to 701 positions. Large scores and 1, 3 and 4 query heads per key head are in it too. The split kernels differ by at most 8.4e-7 of 1 + |output|, and the current kernel by at most 1.3e-6.
- On the real weights, decode against the CPU reference gives a lowest cosine of 1 - 2.0e-12. It gives the same top token at 8 of 8 positions. The other real-weight gates pass unchanged.
- The prompt passes keep their own attention kernels.
