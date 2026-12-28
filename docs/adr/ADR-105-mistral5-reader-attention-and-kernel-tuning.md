# ADR-105: Adaptive SSD reader chunks, batched sparse MQA, and Mistral 5 kernel tuning

Date: 2026-12-28
Status: Accepted

## Context

After `v0.12.0` (ADR-104), `macinfer bench` on Mistral 5 Nano (95B-A7B) measured 139 tokens/s prompt and 16.5 tokens/s decode on Apple M5 Pro (20 GPU cores, 24 GB RAM, macOS 27.2.1, Xcode 27.3 build `27C5035i`). Profiling and code review identified seven bottlenecks across the shared expert reader and the Mistral 5 Metal 4 runner:

1. Expert records on Mistral 5 Nano (3.34 MB), Qwen 4 (2.53 MB), and Gemma 4 (1.19 MB) fell below the 4 MiB default chunk size in `ReaderConfig`. A single demand miss ran on one reader thread at queue depth 1 while three threads slept. `Reader::promote` also allocated a temporary `std::deque` under the queue mutex.
2. In `encode_pass_sparse_mqa`, prompts extending past `index_topk` (2,048 tokens) ran a C++ loop that encoded four sequential dispatches and four barriers per sparse token.
3. Single-token decode in `mistral5_sparse_mqa_attention` launched one threadgroup per query head (16 on Nano), leaving GPU cores idle and gathering the same bfloat16 KV rows 16 times across heads. `mistral5_topk` also emitted tied indices out of position order.
4. `run_prompt_pass` did not prefetch the next MoE block's experts while the current block finished, and it waited for each sub-batch's SSD reads before encoding its Metal commands.
5. `mistral5_matvec_bf16` and the decode MXFP4 expert kernels computed one row per SIMD group, re-reading input vectors on every row. `encode_gdp` and `encode_pass_gdp` split six independent projections across two waves with an extra barrier.
6. Prompt and decode elementwise kernels (`mistral5_embed_pass`, `mistral5_wide_write_pass`, `mistral5_gather_to_f16`, `mistral5_clamped_relu2_f16_pass`, and `mistral5_wide_read_norm`) ran scalar loads and 32-bit integer divisions per element.
7. When `--cache-bonus` was active, `encode_moe_pre_acquire` ranked next-MoE prefetch guesses without the cache bonus or resident-expert bitset.
8. `encode_sparse_mqa` lacked a barrier between `idx_wq_b` reading `scratch[3]` and `idx_k` layer normalization writing `scratch[3]`, causing a write-after-read hazard on sparse decode steps.

## Decision

1. Size `ReaderConfig::chunk_bytes` adaptively in `ExpertStore::open` when the caller leaves the 4 MiB default, `threads > 1`, and `slot_size > 256 KiB`. Compute `ceil(slot_size / threads)` rounded up to 16 KiB pages and clamped to `[256 KiB, 4 MiB]`. Wake one worker thread for single-chunk submits and compact promoted prefetches in place in `Reader::promote`.
2. Add `mistral5_indexer_scores_pass`, `mistral5_topk_pass`, and `mistral5_sparse_mqa_pass_sparse` to batch sparse prompt tokens inside a 32 MiB score slab. Emit `m5_topk_select_row` picks in strictly ascending position order so downstream KV gathers stride forward. Add the missing barrier in `encode_sparse_mqa` between `idx_wq_b` and `idx_k` normalization.
3. Add `mistral5_sparse_mqa_split` and `mistral5_sparse_mqa_merge` for `head_dim == 256` and head counts divisible by 4. Each threadgroup handles 4 query heads over a 128-position chunk (up to 16 chunks), loading each bfloat16 K and V row once into registers and reusing it across all 4 heads. Reuse one 16 KiB threadgroup scratch array across two merge passes to stay well under the 32 KiB Metal limit. Keep `mistral5_sparse_mqa_attention` as a fallback for small test models.
4. Compute next-MoE guess logits during each MoE block's shared expert pass in `run_prompt_pass`, prefetch the top predicted experts after the final sub-batch, and submit every prompt expert sub-batch behind `gate_event` with alternating parameter arenas.
5. Add `mistral5_matvec_bf16_4row` for matrices with at least 1,024 rows and column counts divisible by 4, compute two rows per SIMD group in `mistral5_experts_w1_relu2` and `mistral5_experts_w2_ranked` using `m5_mxfp4_block32_dot2`, and dispatch all six `x`-dependent GDP projections in one wave before convolution.
6. Vectorize `mistral5_embed_pass`, `mistral5_wide_write_pass`, `mistral5_gather_to_f16`, `mistral5_clamped_relu2_f16_pass`, and `mistral5_wide_read_norm[_pass]` with `float4` and `half4` loads and stores on 2D grids while preserving scalar fallbacks for unaligned dimensions.
7. Skip the GPU guess router dispatch when `--cache-bonus > 0` and rank next-MoE prefetch guesses on the CPU using `router_bias_cpu`, `store->cached(next_layer)`, and `options.cache_bonus`.

## Alternatives Considered

1. Keeping a fixed 4 MiB reader chunk size was rejected because every modern 4-bit or 8-bit MoE model in MacInfer other than `gpt-oss` and `DeepSeek-V4` has expert records under 4 MiB, leaving three of four NVMe reader threads idle on single-expert misses.
2. Keeping two separate `float4` threadgroup reduction arrays in `mistral5_sparse_mqa_split` exceeded the 32,768-byte Metal threadgroup memory limit (33,024 bytes). Reusing one 16 KiB array across the lower and upper 128 channels fixed the limit and doubled threadgroup occupancy.
3. Computing `scores_pass` for all 512 prompt tokens at once without a cap was rejected because a 1M-context prompt would require 2 GiB of workspace. Capping the slab at 32 MiB bounds memory while still running 4K-context passes in a single batched step.

## Consequences

Release `macinfer bench` on `/Users/jonathan/.macinfer/models/mistral-5-nano` (Apple M5 Pro, 20 GPU cores, 24 GB RAM, macOS 27.2.1, Xcode 27.3 `27C5035i`):

| Run | Metric | v0.12.0 | After ADR-105 |
| --- | --- | --- | --- |
| Exact (`--cache-bonus 0`) | Prompt (1,016 tokens) | 139 tokens/s (7.31 s) | 145 tokens/s (7.01 s) |
| Exact (`--cache-bonus 0`) | Decode (256 tokens) | 16.5 tokens/s | 17.6 tokens/s |
| Exact (`--cache-bonus 0`) | Cache | 8.32 GB (0 shrinks) | 8.32 GB (0 shrinks) |
| Bonus (`--cache-bonus 0.08`) | Prompt (1,016 tokens) | 128 tokens/s (7.92 s) | 150 tokens/s (6.76 s) |
| Bonus (`--cache-bonus 0.08`) | Misses | 5,550 (7.24 GB cache) | 5,448 (7.00 GB cache) |

All 943 debug tests (ASan, UBSan, `-Werror`) pass, including new unit tests for in-place reader promotion, multi-chunk sparse prompt passes, and split-KV MQA decode attention. Porting Metal 4 `matmul2d` prompt passes to Gemma 4 and GLM-5.3-Flash remains separate work for a follow-up branch.
