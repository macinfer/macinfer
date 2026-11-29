# ADR-036: Prompt passes run attention in tiles on TensorOps

Date: 2026-11-21
Status: Accepted

## Context

The comparison with other engines (ADR-035) showed that prompt reading is MacInfer's largest gap. On gpt-oss-20b on the M5 Pro, MacInfer read 1,040 tokens/s on a 1,024-token prompt and 273 tokens/s on an 8,192-token prompt. llama.cpp read 2,129 and 1,903 tokens/s, and MLX about 3,200. On 2026-11-21 the owner chose faster prompt passes before lever 1, and approved the kernel work.

`bench_prefill --kernels` measured the GPU time of each kind of step. Attention took 50% of a 1,024-token pass, 65% of a 2,048-token pass and 87% of an 8,192-token pass. Prompt passes still used the decode attention kernel: one threadgroup for each token and head, which reads every earlier key and value one at a time.

## Decision

1. A new kernel, `attention_prefill` (`src/kernels/attention_prefill.h`), runs the attention of a prompt pass. A threadgroup takes 64 consecutive tokens of one query head. It walks the visible positions in tiles of 32:
   - matmul2d computes the scores of the tile, S = Q K^T.
   - Each row updates a running softmax, as the decode kernel does. Two neighbor lanes share a row, and a shuffle joins their results.
   - The output of each row shrinks by its new factor, and matmul2d adds P V to it.
   - At the end the head's sink joins the denominator, and the output is stored.
2. The scores come from float32 queries and keys. The weights and the values are half, and every sum is float32. A first version with half queries and keys failed the prompt-pass gate. Real gpt-oss scores are large, so a half rounding moved them enough to change the weights.
3. The one-token path keeps the decode kernel, so decode stays the bit-exact reference. `GpuRunnerOptions::tiled_prompt_attention = false` keeps the decode kernel in prompt passes too.
4. The kernel needs heads of 64 values. For other heads, or on a GPU that cannot build it, prompt passes use the decode kernel. It works with any number of query heads per KV head.
5. `bench_prefill --kernels` prints the GPU time of each kind of step for a prompt pass. The runner now reads the kernel timestamps after each segment of a prompt pass. One 512-token pass has more dispatches than the timestamp heap holds.

## Alternatives Considered

- Tiles of 8 tokens times the 8 query heads of one KV head. Each loaded key then serves 64 rows too. With float32 queries and keys this layout does not fit in 32 KB of threadgroup memory. It also needs a copy of the queries, because the rows of the tile are not evenly spaced in memory.
- The "linear" cooperative tensors of MPPTensorOpsMatMul2d.h. A thread then owns whole rows of a tile, so the softmax needs no threadgroup memory. They need macOS 27.3 as the deployment target, and the M5 Pro runs macOS 27.2.1.
- A key cache in half for prompt passes. It halves the reads, but it changes the cache that the decode path reads, and the scores need float32 anyway.

## Consequences

Measured on 2026-11-21 on the M5 Pro with gpt-oss-20b and Xcode 27.3 beta 2, on the power adapter. `bench_prefill`, prompts from `p8192.txt`, every expert in RAM, best of 3 runs:

| Prompt | Decode kernel | Tiled, first version | Tiled, tuned |
| --- | --- | --- | --- |
| 1,024 tokens | 0.981 s, 1,043 tokens/s | 0.504 s, 2,033 tokens/s | 0.493 s, 2,077 tokens/s |
| 2,048 tokens | 2.782 s, 736 tokens/s | 1.085 s, 1,888 tokens/s | 1.031 s, 1,986 tokens/s |
| 8,192 tokens | 30.59 s, 268 tokens/s | 6.086 s, 1,346 tokens/s | 5.316 s, 1,541 tokens/s |
| Attention, share of the GPU time at 8,192 tokens | 87% | 38% | 30% |

The tuning made three changes. The softmax uses the fast `exp2` with the scale folded in, and two lanes per row. The key and value tiles load four values at a time.

- Prompt reading is 2.0 times faster at 1,024 tokens and 5.8 times faster at 8,192 tokens. Against ADR-035, MacInfer now reads 98% of llama.cpp's speed at 1,024 tokens and 81% at 8,192 tokens. MLX stays about 1.5 to 2.1 times faster.
- The gates hold:
  - The prompt-pass gate against transformers: the worst cosine similarity is 0.999998871597, and 61 of 61 tokens reach 0.99999. Before this change, it was 0.99903 and 58 of 61. A router near tie tips the other way with these numbers (ADR-031), so the better value is luck, not a rule.
  - The greedy gate (ADR-033) with prompt passes: 9 prompts write all their golden tokens. The Italian prompt splits at its near tie, token 38 with a golden gap of 0.00068, which the rule allows.
  - The one-token paths are unchanged.
- New kernel tests compare the tiled kernel with `cpu::attention` on random rows: a sliding window over a ring, full attention from position 0 and after an earlier pass, and other head groups. The largest error is 6e-4, and the bounds are about four times higher. A mask off by one position and a missing rescale each fail the tests.
- The first full version had a race. After the last tile, two SIMD groups wrote the final factors while the other two still read the factors of the last rescale. A barrier fixed it. Each test now ran three times with the same result.
- The experts are now the largest part of a prompt pass: 72% of the GPU time at 1,024 tokens. They are the next step: tile shapes and order, and one dispatch for all experts of a layer.
- The attention reaches about 4 TFLOP/s at 8,192 tokens, far below the matmul2d peak. Larger key tiles and less threadgroup traffic can raise it later.
- Nothing ran on an M1-class GPU. Without Metal 4 tensors the runner reads a prompt token by token, as before (ADR-031).
