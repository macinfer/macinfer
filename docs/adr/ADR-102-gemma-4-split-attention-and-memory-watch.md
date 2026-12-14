# ADR-102: Gemma 4 split-KV attention, parallel down projection, and memory watch

Date: 2026-12-14
Status: Accepted

## Context

Long multi-turn `macinfer chat` runs on `google/gemma-4-26B-A4B-it` (up to 2,310 context positions on an Apple M5 Pro with 24 GB unified memory, macOS 27.2.1 (26B131), Xcode 27.3 beta `27C5035i`, release build) showed two regressions as context grew past 1,024 tokens and runs exceeded 5 minutes:

- GPU busy time grew from 41.5 ms/token at short context (positions 38 to 166) to 50.2 ms/token across 1,957 tokens (up to position 2,224). In `src/kernels/gemma4_attention.h`, decode attention launched only 16 threadgroups (one per query head), read KV rows with scalar 2-byte `bfloat` loads, and re-read each KV row 2x on sliding layers (`head_dim = 256`) and 8x on global layers (`head_dim = 512`).
- Non-SSD GPU idle grew from 20.5 ms/token on a 128-token run to 68.1 ms/token (133.282 s over 1,957 tokens) during back-to-back 5-minute runs. `gemma4::GpuRunner` lacked `experts::CacheWatch` (ADR-093), shrinkable cache blocks, `warm_up()`, and `CachePolicyConfig{.shared_pool = true}` (ADR-052, ADR-056).

## Decision

1. Add vectorized split-KV decode attention kernels `gemma4_attention_split` and `gemma4_attention_merge` in `src/kernels/gemma4_attention.h` and `Gemma4SplitAttentionParams` in `src/kernels/gemma4_params.h`, following the ADR-079 pattern of `inkling2_attention_split.h`.
   - Each 256-thread threadgroup processes one `(kv_head, chunk)` pair, cooperatively loading KV tiles via 8-byte `bfloat4` loads into 8 KiB of threadgroup memory so all query heads in the GQA group read each KV row from DRAM once (2x fewer KV reads on sliding layers, 8x fewer on global layers).
   - Use a 4-float header (`MACINFER_GEMMA4_SPLIT_STRIDE = 4 + 512`) so `float4` partial accumulator stores at `dst + 4` stay 16-byte aligned.
   - Activate split-KV decode attention when `tokens == 1`, `count >= 128`, `head_dim` is a multiple of 128 up to 512, and `heads / kv_heads` divides 8, targeting ~32 threadgroups (4 chunks on 8-KV-head sliding layers, 16 chunks on 2-KV-head global layers).
2. Replace serial-over-experts `gemma4_experts_down_accum` in the decode path with parallel `gemma4_experts_down_ranked` (launching `top_k * ceil(hidden / 8)` threadgroups) plus deterministic `gemma4_experts_reduce` (multiplying by `router_weights_buf_` in rank order `0..top_k-1`). This gives 8x more threadgroup parallelism on `down_proj` while preserving bit-for-bit FMA parity with `gemma4_experts_down_accum`.
3. Bring `gemma4::GpuRunner` to parity with the other families for memory management and cache policy:
   - Enable `CachePolicyConfig{.shared_pool = true}` by default (ADR-052).
   - Allocate expert cache slots in 512 MiB shrinkable blocks (`block_bytes`) and wire `experts::CacheWatch` (ADR-093) plus `ExpertStore::shrink()` after each decode token (ADR-056), draining `awake_queue_` timings each token.
   - Run a `warm_up()` command buffer at the end of `GpuRunner::open()` so Metal wires residency sets once at load instead of stalling the first prompt.
   - Add `GpuRunnerOptions::prefetch_guesses` (default 2 when opt-in `prefetch` is enabled, matching ADR-049).

## Alternatives Considered

- Overlapping dense MLP and cached hit experts with SSD misses by splitting each miss layer into two command buffers (`CB_hit` ungated + `CB_miss` gated). Measured on the 128-token greedy benchmark on `google/gemma-4-26B-A4B-it`, splitting every miss layer increased total submits from 4,015 to 7,335, caused GPU idle to rise from 10.520 s to 21.951 s, and slowed decode from 9.2 tokens/s to 5.3 tokens/s. In addition, Metal 4 does not implicitly serialize two separate commits without an inter-CB event, so fast cache reads let `CB_miss` race with `CB_hit`. We removed the split-CB path and kept one command buffer per layer with `encode_ahead` and `keep_gpu_awake`.
- Using a 2-float header (`2 + 512` floats) in `gemma4_attention_split` partials. Writing `float4` values at `dst + 2` was only 8-byte aligned and corrupted attention outputs starting at position 128 on the real 26B-A4B checkpoint. Padding the header to 4 floats (`dst + 4`) restored exact agreement with `gemma4_attention` (tested with sharp peaked softmax scores in `Gemma4AttentionKernel.SplitMatchesReferenceOnDim256And512`).

## Consequences

Release benchmarks on Apple M5 Pro (24 GB unified memory, macOS 27.2.1 (26B131), Xcode 27.3 beta `27C5035i`), `google/gemma-4-26B-A4B-it`, `--temperature 0`:

1. Two-turn long-context C++23 chat stress test (`--context 4096 --max-tokens 1024`, reaching 2,224 to 2,315 positions, past 2x the 1,024-token sliding window):
   - Before (ADR-101): Turn 1 7.2 tokens/s (168 read in 6.3 s, 1,024 written), Turn 2 6.0 tokens/s (101 read in 4.4 s, 933 written), total wall time 5m 11s, 84.4% hit, SSD wait 77.055 s, GPU busy 98.296 s (50.2 ms/token), GPU idle 210.337 s (non-SSD idle 133.282 s, 68.1 ms/token).
   - After (ADR-102): Turn 1 13.4 tokens/s (168 read in 5.9 s, 1,024 written, +86%), Turn 2 9.2 tokens/s (101 read in 3.3 s, 1,024 written, +53%), total wall time 3m 19s (1.56x faster for more tokens), 80.8% hit after 6 dynamic shrinks (11.80 GB down to 8.52 GB), SSD wait 96.536 s, GPU busy 71.273 s (34.8 ms/token, -31%), GPU idle 125.154 s (non-SSD idle 28.618 s, 14.0 ms/token, 4.9x lower).
2. Short 128-token greedy benchmark (`--context 2048`):
   - Prompt improved from 2.461 s (15.4 tokens/s) to 1.963 s (19.4 tokens/s, +26%) via `warm_up()`.
   - GPU busy dropped from 5.319 s to 4.864 s (-8.6%), matching the baseline greedy output word for word.
3. All synthetic GPU, split-attention, and ranked-down tests pass with ASan and UBSan (`Gemma4Gpu.*`, `Gemma4AttentionKernel.*`), with exact bit-for-bit agreement between `gemma4_experts_down_ranked` + `gemma4_experts_reduce` and `gemma4_experts_down_accum`.
