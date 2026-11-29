# ADR-080: Inkling-2-Mini keeps its attention caches in bfloat16

Date: 2026-11-29
Status: Accepted

## Context

The GPU runner of Inkling-2-Mini kept its keys and values in float32. A global layer run keeps one row per position up to the context, and the 8 global runs took 64 KiB per position: 2 GiB at 32,768 positions and 8 GiB at 131,072. The 40 window runs keep rings of 1,024 rows, and a copy of the rolling state took 339.4 MB. The model supports 1,048,576 positions, so the caches set the longest context that fits next to the expert cache on 24 GB. ADR-079 also found that at 31.2K positions the global attention of decode reads its rows at about 92% of the RAM's speed. So fewer bytes per row make it faster.

The reference keeps its cache in the model's dtype. In transformers' `inkling2_loop` port, the length limits of the keys and the norm of the values end with `.to(input_dtype)` before `cache.update()`. The published checkpoint has `"dtype": "bfloat16"` in `config.json`. So the reference's cache holds bfloat16, rounded right after the limits. bfloat16 has the range of float32, so it cannot overflow, unlike float16.

The owner approved the kernel changes on 2026-11-29.

## Decision

1. The KV caches of all 48 layer runs hold bfloat16, the global caches and the window rings alike. Each kernel converts the values that it reads to float32, and all arithmetic stays float32. The convolution states and the work buffers stay float32.
2. The writers round to the nearest bfloat16 value, ties to even:
   - Decode: `inkling2_head_limit_bf16` writes the keys and values straight into their cache row.
   - Prompt passes: `inkling2_head_limit_pass_rounded` rounds the pass's keys and values in place and keeps them as float32. The pass's attention then reads the values that the cache keeps, and `inkling2_kv_store_pass` and `inkling2_stage_pass` copy them exactly.
3. The readers take bfloat16: `inkling2_attention`, `inkling2_attention_split`, `inkling2_attention_pass` and `inkling2_attention_tiled`. A lane of the split kernel reads its 4 values of a row as one `bfloat4`. The tiled kernel gives the bfloat16 rows straight to `matmul2d`, which takes float32 times bfloat16 for the scores and half times bfloat16 for the mix of the values. The staging buffer of a window layer holds bfloat16 too.
4. The CPU reference rounds its keys and values to bfloat16 (`round_to_bf16`) when `config.json` gives bfloat16 as the dtype (`Inkling2Config::bf16_kv_cache`), as transformers does. The small test model and the real-layer fixtures ran in float32, so their tests keep a float32 cache on the CPU.
5. The state copies follow the new sizes: `entry_bytes` gives 32 KiB per position, and the rolling state takes 171.6 MB. The slot file format does not change. A slot from before has entries and a rolling state twice as large, so `restore_entries` and `restore_rolling` reject it. Then the server removes the slot and reads the conversation again (`PrefixState`). No code shared with DeepSeek-V4 changes.

6. After the measurements below, the owner chose 65,536 positions as the default `--context` of `macinfer serve` for Inkling-2-Mini, instead of 32,768. The global caches then take 2 GiB, and the expert cache keeps 9.46 GB on a 24 GB Mac. Longer contexts take `--context`.

## Alternatives Considered

- float16. It has more bits of fraction, but its range ends at 65,504, and it is not the reference's format.
- Keep float32 and only raise the context. The global caches then take 8 GiB at 131,072 positions.
- FP8 codes with a scale. They take a quarter of float32, but the reference does not round to FP8, so the answers would move further from it.
- Round in the reader only. The cache would still take float32 bytes.

## Consequences

The runs used the M5 Pro with Xcode 27.3 beta 2 (27C5035i) and the release build. `bench_inkling2_decode` read the first 2,048, 16,384 or 31,232 tokens of `docs/design.md` and the ADRs, then generated 64 tokens with a fixed 8 GB cache and `--time-attention`. The binaries of `main` (f2a585d) and of this change ran in turns, two rounds:

| Prompt | Decode before | After | Prompt before | After | Global attention kernel before | After | Window attention kernel before | After |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2,048 | 21.46, 21.45 tokens/s | 22.04, 21.54 | 665, 729 tokens/s | 704, 703 | 0.67 ms | 0.49 ms | 2.21 ms | 1.62 ms |
| 16,384 | 19.50, 19.38 tokens/s | 17.95, 20.46 | 617, 619 tokens/s | 634, 635 | 4.26 ms | 2.36 ms | 2.20 ms | 1.63 ms |
| 31,232 | 19.19, 19.37 tokens/s | 20.98, 20.94 | 568, 559 tokens/s | 606, 608 | 7.83 ms | 4.25 ms | 2.21 ms | 1.63 ms |

The kernel times are per decoded token.

- At 31,232 positions both builds generated the same 64 tokens (the same checksum). Decode is 8.7% faster there, and a prompt pass 7.7% faster: the attention of the passes took 22.0 to 22.3 s instead of 28.5 to 28.6 s.
- At 2,048 and 16,384 positions the builds generated other tokens, so they read other experts from the SSD. The first round at 16,384 had slow first tokens after the prompt, from expert reads. Its tokens 33 to 64 ran at 20.38 tokens/s, against 20.14 before.
- The global attention kernel takes 54% of its time before at 31.2K positions, and the window kernel 74%.
- The caches and buffers of the runner take 1.20 GB at 31,232 positions instead of 2.40 GB. At 131,072 positions the global caches take 4 GiB instead of 8.
- Tests:
  - `Inkling2PassKernels.KeyAndValueLimitsRoundLikeTheCpu`: both writers give the float32 kernel's result rounded as `round_to_bf16` rounds it, bit for bit.
  - The pass and decode attention still store the same rows, bit for bit.
  - On the real weights, the GPU against the CPU reference with the bfloat16 cache gives a lowest cosine of 1 - 1.4e-7 and a largest row error of 3.1e-4, with the same top token at 8 of 8 positions. With float32 caches on both sides it was 1 - 2.1e-12 and 1.6e-6. A key that the GPU and the CPU compute 1e-7 apart can round to two neighboring bfloat16 values. The format alone moves the CPU reference by a row error of 2.7e-2, so the GPU is about 85 times closer to the bfloat16 reference than to the float32 one.
  - A prompt pass of 64 tokens with float inputs against the same tokens one by one: cosine 1 - 2.0e-3, the same top token and the same 4 greedy tokens. With float32 caches it was 1 - 1e-9 or closer.
  - On the small model with random weights, the routers sit near ties, so one bfloat16 step can change an expert. The GPU against the bfloat16 CPU reference gives a row error of 8.4e-3. The format alone moves the reference by 0.87.
  - The chat gate answers Paris and Rome, as before.
- Saved conversations from before the change load once as a miss, and the server reads them again.

### The longest context on 24 GB

`macinfer serve` takes its automatic expert cache from the GPU working set (19.07 GB on the M5 Pro). It leaves room for the fixed weights, the caches, a margin and the copies of the rolling state. The expert cache that stays at each `--context`:

| Context | Expert cache | Share of the experts |
| --- | --- | --- |
| 32,768 | 10.54 GB | 67% |
| 65,536 | 9.46 GB | 60% |
| 131,072 | 7.31 GB | 47% |
| 196,608 | 5.17 GB | 33% |
| 262,144 | 3.02 GB | 19% |
| 327,680 | 0.87 GB | 6% |

At 393,216 positions the model does not load. With float32 caches each context took twice the bytes.

`bench_inkling2_decode` then filled three contexts with a prompt from the repository's text and the server's cache size, and generated 64 tokens:

| Context | Prompt | Decode | Global attention kernel per token | Expert misses |
| --- | --- | --- | --- | --- |
| 131,072 | 306 s, 428 tokens/s | 14.38 tokens/s | 17.55 ms | 5.9% |
| 196,608 | 545 s, 361 tokens/s | 11.25 tokens/s | 25.58 ms | 11.3% |
| 262,144 | 858 s, 305 tokens/s | 9.77 tokens/s | 34.01 ms | 13.3% |

The expert cache did not shrink in any of the runs. The attention of the prompt passes took 62% to 74% of the prompt's time: its work grows with the square of the context. 1,048,576 positions would need 32 GiB for the global caches alone.
