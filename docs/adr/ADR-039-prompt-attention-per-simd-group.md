# ADR-039: The prompt attention reads the cache directly, and each SIMD group works alone

Date: 2026-11-21
Status: Accepted

## Context

After ADR-036 and ADR-038, MacInfer read an 8,192-token gpt-oss-20b prompt at 1,714 tokens/s on the M5 Pro, and llama.cpp at 1,903 (ADR-035). Attention still took about 30% of the GPU time of that prompt. On 2026-11-21 the owner chose a second round on attention before milestone 8.

The kernel of ADR-036 copied each tile of keys and values into threadgroup memory, with four threadgroup barriers per tile. The 32 KB of threadgroup memory limited its key tiles to 32 positions. Experiments that removed one part of the kernel at a time split the GPU time of attention at 8,192 tokens, measured with kernel timestamps:

| Part | Time |
| --- | --- |
| The whole kernel, after a first step that reads the cache directly | 3.12 s |
| The score product | about 0.93 s |
| The value product | about 0.94 s |
| The rest: the softmax, the score tile in threadgroup memory, the barriers | about 1.36 s |

`relaxed_precision` on either product saved about 0.43 s, but it failed the prompt-pass gate or the greedy gate. A padding of the tile rows against bank conflicts saved little.

## Decision

1. matmul2d reads the queries, the keys and the values where they are: in the activation buffer and in the float32 KV cache. Nothing copies them into threadgroup memory. The value product multiplies half weights with float32 values.
2. Each SIMD group works alone on 32 consecutive tokens of one query head. A threadgroup has 4 SIMD groups, on 128 consecutive tokens of the same head, so they read the same keys close in time. The scores stay in registers. `reduce_rows` gives each row's largest score and its sum of weights. Only these row values and the half weights pass through threadgroup memory, in each SIMD group's own part. No threadgroup barrier remains.
3. A key tile is 64 positions, and tiles start at multiples of 64. `KvCacheConfig::row_multiple` rounds every layer's rows up to a multiple of it. The GPU runner asks for 64, so a tile never crosses the end of a sliding window's ring or of a buffer. For gpt-oss-20b, a ring of 639 rows becomes 640. If a layer's rows are not a multiple of 64, the runner uses the decode kernel in prompt passes.
4. The KV cache starts at zero. A tile reads rows that a row of the tile must not see, with a weight of 0. A weight of 0 times NaN gives NaN.
5. The greedy gate (ADR-033) uses a near-tie limit of 0.1 for runs that read their prompt in passes. The one-token path keeps the limit of 0.001. The owner chose this on 2026-11-21, after the traces below. It replaces item 7 of ADR-033.

## Alternatives Considered

- Keep the kernel of ADR-036, which passed the greedy gate. It was slower, and it passed by chance, as the consequences show.
- Accept a split on a prompt pass only after a router flip that the routing traces show. That is exact, but it needs two traced runs in the test.
- `relaxed_precision` on the score or the value product. It failed the gates, as the context shows.
- Larger tiles in threadgroup memory. A score tile of 64 x 64 floats and a key tile of 64 floats do not fit next to each other in 32 KB.
- The "linear" cooperative tensors, which hand a row of scores to one thread. They need macOS 27.3 as the deployment target (ADR-036). `reduce_rows` and the per-SIMD-group products work on macOS 27.2.

## Consequences

Measured on 2026-11-21 on the M5 Pro with gpt-oss-20b and Xcode 27.3 beta 2, on the power adapter. `bench_prefill`, every expert in RAM, best of 3 runs:

| Prompt | Before (ADR-038) | Cache read directly, 64-position tiles | Per SIMD group | llama.cpp (ADR-035) |
| --- | --- | --- | --- | --- |
| 1,024 tokens | 2,403 tokens/s | 2,415 tokens/s | 2,482 tokens/s | 2,129 |
| 2,048 tokens | 2,249 tokens/s | 2,305 tokens/s | 2,388 tokens/s | |
| 8,192 tokens | 1,714 tokens/s | 1,761 tokens/s | 1,896 tokens/s | 1,903 |

- An 8,192-token prompt now reads at 99.6% of llama.cpp's speed, and shorter prompts faster than llama.cpp. MLX stays 1.3 to 1.7 times faster. Attention is 24% of the GPU time at 8,192 tokens.
- The kernel tests give the same errors as before: the largest is 3.3e-4, the mean 4e-5 or less. Each test ran three times with the same result. A new KV cache test checks the rounding of the rows and the zeroed bytes.
- The prompt-pass gate against transformers holds: worst cosine similarity 0.999035, 58 of 61 tokens at 0.99999 or more.
- The greedy gate on prompt passes (ADR-033) fails. On the C++ LRU-cache prompt, the run takes the golden runner-up at token 49. The golden gap there is 0.047, above the near-tie limit of 0.001. The router traces show the cause that ADR-031 describes. With prompt passes, 17 of the 154 tokens of that run pick another expert in at least one layer, almost always the fourth expert: router near ties that the half inputs of a prompt pass tip. The KV cache of the prompt then differs, and later logits move. With the earlier kernels the same gate passed, or split only at the real near tie. So the result is chance, not a property of a kernel.
- With the limit of 0.1 for prompt passes, the greedy gate passes on all three paths. 3.8% of the golden tokens have a gap below 0.1, so a fault that moves the logits still fails the gate. The prompt-pass gate against transformers stays the precision gate of prompt passes.
- Decode is not affected: the one-token path keeps the decode kernel and the strict limit.
