# ADR-082: DeepSeek-V4 keeps its window rings and compressed entries in bfloat16

Date: 2026-11-29
Status: Accepted

## Context

The GPU runner of DeepSeek-V4 kept its attention caches in float32: the window ring of each layer (128 rows of 512 values) and the compressed entries of the compressor and of the indexer's compressor. The entries grow with the context, so the caches set the longest context next to the expert cache on 24 GB. At 1,048,576 positions the model did not load.

`inference/model.py` keeps these caches in its default dtype, bfloat16 for the published checkpoint (`"torch_dtype": "bfloat16"` in `config.json`). Before a row goes into the cache, the reference rounds the 448 values without RoPE through FP8 with power-of-two scales (`act_quant(kv[..., :-rd], 64, ...)`), and every value of an indexer entry through FP4. bfloat16 holds those values exactly. So only the 64 RoPE values of a row round, as they do in the reference.

ADR-080 made the same change for Inkling-2-Mini. The owner approved the kernel changes for DeepSeek-V4 on 2026-11-29.

## Decision

1. The window rings and the compressed entries hold bfloat16. The arithmetic stays float32.
2. The rows are built as before, in float32: the RMS norm, RoPE, Hadamard transform and round trips run on a scratch row. A new kernel, `v4_store_bf16`, then converts the row into the cache. In decode the scratch rows are the work buffers `kv_row` and `entry`. In a prompt pass the new entries go to `pass_entries`, and `compressor_pass_emit` writes row j for chunk `first_chunk + j`. The shared kernels (`rms_norm`, `rope_pairs`, `hadamard`, `round_trip`) do not change.
3. A pass's kv rows stay float32, but `v4_round_bf16` rounds them in place to bfloat16 values. Its attention then reads the values that the ring keeps, and `v4_ring_store` copies them exactly.
4. The readers take bfloat16:
   - `indexer_scores` and `indexer_pass_scores` read a lane's 4 values as one `bfloat4`.
   - `v4_attention` gives each lane the values 4l to 4l + 3 of every 128, read as one `bfloat4`, for the scores. Each thread reads its 2 values of a row as one `bfloat2` for the weighted sum.
   - `v4_attention_pass` uses the same layout of values per lane, so it still gives decode's bits. Its tile loader finds the source of each row once and reads 4 values at a time.
   The runner now needs heads of a multiple of 128 values, at most 512.
5. The CPU reference rounds its window rows and compressed entries to bfloat16 (`round_to_bf16`) when `config.json` gives bfloat16 (`DeepseekV4Config::bf16_kv_cache`). The small test model and the reference fixtures ran in float32, so their tests keep a float32 cache on the CPU.
6. The state copies follow the new sizes. The rolling state takes 17.0 MiB instead of 22.4 MiB. Slots from before fail the size checks, and the server reads their conversation again, as in ADR-080.

## Alternatives Considered

- Convert in the shared kernels. `rms_norm`, `rope_pairs` and `round_trip` would need bfloat16 outputs for other callers too. One store kernel at the end is smaller.
- FP8 codes for the 448 values without RoPE. They are exact too, and take half of bfloat16, but every reader would decode FP8 with a scale. It stays an option for later.
- Keep the old layout of values per lane and only change the types. The first version did that. Its decode kernel read bfloat16 one value at a time, and in four rounds it took 13.0 to 18.6 ms per token against 13.5 to 14.3 ms before.

## Consequences

The runs used the M5 Pro with Xcode 27.3 beta 2 (27C5035i) and the release build. `bench_v4_decode --prompt 2048 --tokens 64 --kernel-times` with its default 4 GB cache ran the binaries of `main` (0758d14) and of this change in turns, four rounds:

| | Before | After |
| --- | --- | --- |
| Decode attention kernel, per token | 11.67 to 14.40 ms | 6.59 to 7.11 ms |
| Prompt attention kernel, 2,048 tokens | 3.07 to 3.28 s | 2.59 to 2.60 s |
| Prompt | 169.0 to 172.7 tokens/s | 169.6 to 180.4 tokens/s |
| Decode | 4.80 to 5.00 tokens/s | 4.38 to 4.87 tokens/s |

- Decode waits for the SSD most of the time. In a run without kernel timestamps, the GPU was busy 57.6 ms per token before and 58.5 ms after, and the expert waits took 128.8 ms and 139.8 ms. The generated text differs after its 9th token, because the RoPE values now round, and the new text missed 30.2% of its experts instead of 29.1%. The prompt reads the same tokens in both builds, so its speed is the fair comparison.
- The quality test of ADR-059 (100 questions, exact model, greedy) ran with both binaries: 98 right before and 99 after. Only code-05 differs, right only after. The sign test gives p = 1.0. The final answer is the same in 99 of 100 replies, but the wording of most replies changes once a rounded value tips a token.
- `macinfer serve` takes its automatic expert cache from the GPU working set (19.07 GB) after the caches:

  | Context | Expert cache before | After |
  | --- | --- | --- |
  | 65,536 | 8.12 GB | 8.57 GB |
  | 262,144 | 5.41 GB | 7.22 GB |
  | 524,288 | 1.80 GB | 5.41 GB |
  | 1,048,576 | does not load | 1.80 GB |

- Tests:
  - `V4Attention.Bf16RowsRoundLikeTheCpu`: both new kernels round as `round_to_bf16` does, bit for bit, also at ties. Metal flushes subnormal floats to zero, and a cache row never holds such small values.
  - The pass and decode attention kernels still give the same bits (`V4Prompt.AttentionPassMatchesDecodeTokenByToken`).
  - On the small model with random weights, the GPU matches the bfloat16 CPU model within 3e-7 for the first 12 decoded tokens and within 2.5e-2 for all 36, and a pass within 1.5e-2. The format alone moves the CPU model by up to 0.68. The routers of this model sit near ties, so one bfloat16 step can change an expert.
  - On the real weights, the GPU against the reference run in float32 gives logit cosines from 1 - 3.7e-4 to 1 - 2.1e-3, like the CPU model's own. It keeps the reference's top token at 7 of 8 positions. At the 8th, the reference's two best tokens differ by 0.019, and the GPU picks the token that the float32 CPU model picks too.
