# ADR-038: The prefill matmuls use tiles of 32 tokens by 128 outputs

Date: 2026-11-21
Status: Accepted

## Context

After the tiled prompt attention (ADR-036), the MXFP4 expert matmuls were the largest part of a prompt pass. For gpt-oss-20b on the M5 Pro, they took 72% of the GPU time of a 1,024-token prompt. The prefill matmuls used the tile of Apple's example since ADR-028: 64 tokens by 32 outputs, with 4 SIMD groups.

A prompt pass gives each expert a group of tokens of any size. Take the routing trace of `p1024.txt`. In its first 512-token pass, the groups have 0 to 462 tokens, with a median of 9 to 57 per layer. A tile covers whole multiples of its token count. So with 64-token tiles the experts computed 1.55 times their real rows. With 32-token tiles that is 1.25 times, and with 128-token tiles 2.22 times.

## Decision

1. The prefill matmuls (`matmul_bf16`, `matmul_mxfp4`, `matmul_f16`) compute tiles of 32 tokens by 128 outputs, with 4 SIMD groups. Each SIMD group computes 1,024 values, 32 x 32, the size that the design doc's notes on Apple's M5 guide name. `MACINFER_MATMUL_TILE_TOKENS`, `MACINFER_MATMUL_TILE_OUTPUTS` and `MACINFER_MATMUL_SIMDGROUPS` in `params.h` set the tile for the kernels and the host.
2. The experts keep one dispatch per expert. The estimate below shows that the matmuls run near the speed of matmul2d, so fewer dispatches can save little.

## Alternatives Considered

Each tile shape ran in real prompt passes: `bench_prefill`, gpt-oss-20b, every expert in RAM, best of 3 runs, tokens per second. The outputs are in `bench/results/prefill-kernels-apple-m5-pro-24gb-20261121/tiles*.txt`, on the measuring Mac only: that folder is not in git.

| Tile (tokens x outputs, SIMD groups) | Values per SIMD group | 1,024 tokens | 8,192 tokens |
| --- | --- | --- | --- |
| 64 x 32, 4 (before) | 512 | 2,099 | 1,562 |
| 32 x 32, 4 | 256 | 1,808 | 1,377 |
| 32 x 64, 4 | 512 | 1,999 | 1,502 |
| 64 x 64, 4 | 1,024 | 2,071 | 1,558 |
| 128 x 32, 4 | 1,024 | 1,626 | 1,294 |
| 16 x 128, 4 | 512 | 2,094 | 1,546 |
| 32 x 128, 4 (chosen) | 1,024 | 2,385 to 2,403 | 1,674 to 1,714 |
| 32 x 128, 8 | 512 | 1,948 | 1,463 |
| 32 x 128, 2 | 2,048 | 1,112 | 947 |
| 32 x 256, 4 | 2,048 | 1,094 | 928 |
| 32 x 256, 8 | 1,024 | 2,317 | 1,676 |
| 64 x 128, 4 | 2,048 | 1,081 | 921 |
| 64 x 128, 8 | 1,024 | 2,080 | 1,549 |

- The shapes with 2,048 values per SIMD group run at about half the speed. Fewer values per SIMD group are slower too.
- Among the shapes with 1,024 values per SIMD group, the ones with 32 tokens pad the experts' groups the least, so they win. With 128 tokens the padding grows to 2.22 times the real rows.
- One dispatch for all experts of a layer was not built. A 512-token pass runs about 102 GFLOP of expert matmuls per layer. At the measured speed the experts then reach about 17.5 TFLOP/s on their real rows, and about 22 TFLOP/s with the padded rows. matmul2d peaks at about 24 TFLOP/s on this Mac (ADR-028).

## Consequences

Measured on 2026-11-21 on the M5 Pro with gpt-oss-20b and Xcode 27.3 beta 2, on the power adapter. `bench_prefill`, every expert in RAM, best of 3 runs:

| Prompt | Tile 64 x 32 | Tile 32 x 128 | llama.cpp (ADR-035) | MLX (ADR-035) |
| --- | --- | --- | --- | --- |
| 1,024 tokens | 2,077 tokens/s | 2,403 tokens/s | 2,129 | 3,163 |
| 2,048 tokens | 1,986 tokens/s | 2,249 tokens/s | | |
| 8,192 tokens | 1,541 tokens/s | 1,714 tokens/s | 1,903 | 3,239 |

- Together with ADR-036, a 1,024-token prompt reads 2.3 times as fast as before the two changes, and an 8,192-token prompt 6.4 times as fast. MacInfer now reads a 1,024-token prompt faster than llama.cpp, and an 8,192-token prompt at 90% of its speed.
- The gates hold: the whole-model check, the prompt-pass gate against transformers and the greedy gate give the same results as with the old tile.
- The kernel timestamps of `bench_prefill --kernels` make each dispatch wait for the one before. With the smaller tiles there are more dispatches, so the timestamps show a larger share for the experts than they take in a real pass. The end-to-end time is the measure.
- At 8,192 tokens, attention is still about 30% of the GPU time. A faster attention for long prompts is the next lever there. The shared memory of a threadgroup (32 KB) limits the tile sizes of ADR-036.
- MLX stays 1.3 to 1.9 times as fast. Its lead is largest on long prompts.
- The tile is the same on every chip. A chip with other Neural Accelerators can prefer another shape, so the tile is a default and not a rule (ADR-010).
