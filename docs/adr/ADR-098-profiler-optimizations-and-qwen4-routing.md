# ADR-098: Profiler-driven CPU, kernel, zero-copy load, and Qwen 4 routing optimizations

Date: 2026-12-09
Status: Accepted

## Context

Xcode Instruments (`Metal System Trace` and `Time Profiler`, Xcode 27.3) profiled `qwen4-35b-a3b-fp8` on an Apple M5 Pro (20 GPU cores, 18 CPU cores, 24 GB unified RAM, macOS 27.2.1). The traced command ran a 2,423-token prompt and 64 greedy decode tokens with a 6 GB expert cache.

The traces showed six concrete bottlenecks across CPU, memory loading, and GPU execution:

1. `CommandQueue::wait_polling` used 2,010 of 4,589 post-load CPU samples (43.8% of all CPU time across threads). The loop called `std::chrono::steady_clock::now()` on every iteration, and `qwen4/gpu_runner.cpp` spun for 2,000 us instead of the 200 us limit in DeepSeek-V4 and Inkling-2.
2. `sampler::argmax` took 46.47 ms across 64 tokens (0.726 ms per token) on 248,320 float32 logits. The branchy NaN and index checks blocked NEON vectorization. `qwen4::open_runner` also copied all 993 KB of logits per token even when top-k filtering was off.
3. `NgramTable::row` took 265 CPU samples (251 ms in prefill, 14 ms in decode). Prefill called `ngram_rows` one token at a time, and each byte called `e4m3` across translation units.
4. `pass_prefetch` spent 44 CPU samples inside `std::partial_sort` over 256 expert indices per token per layer, even though only the unordered set of top-K indices matters.
5. `GpuRunner::Impl::place` spent 925 of 1,156 load CPU samples (80%) inside `_platform_memmove`, copying 4.88 GB of BF16 weights from mapped `fixed.safetensors` into newly allocated Metal buffers.
6. During decode, the GPU was busy for 45.3% of wall time (1,657 ms of 3,655 ms) and idle for 54.7% waiting on cold expert reads. On the GPU side, FP8 expert matvecs multiplied by `256.0f` and block scales on every 4-weight vector, `qwen4_topk` ran 32 bit-by-bit scans (96 barriers), `qwen4_rms_norm` used scalar loads, and sparse attention read every KV head 8 times with scalar `ushort` loads (noted as open in ADR-092).

## Decision

1. Vectorize `sampler::argmax` on ARM64 with two-pass NEON (`vmaxnmq_f32` from NaN to find the exact non-NaN maximum, then `vceqq_f32` to return the first matching index). Skip the per-token logits copy in `qwen4::open_runner` when top-k filtering is off.
2. Add a fast-path check and a 64-poll `yield` batch between clock checks in `CommandQueue::wait_polling`. Lower the Qwen 4 spin window from 2,000 us to 200 us to match DeepSeek-V4 and Inkling-2.
3. Inline `e4m3` as a `constexpr` table lookup in `model/qwen4/linear.hpp`. Add `NgramTable::decode_rows` with 8-row software prefetching, and compute all n-gram rows once per prefill chunk in `run_pass`. Replace `std::partial_sort` in `pass_prefetch` with a stack-allocated top-K scan.
4. Optimize Qwen 4 Metal kernels:
   - Hoist the `256.0f` E4M3 unscale out of the reduction loop and multiply each quad dot product by its scalar block scale in `qwen4_matvec_fp8`, `qwen4_experts_gate_up`, and `qwen4_experts_down`.
   - Vectorize `qwen4_rms_norm` with `float4` loads and stores, and 2x-unroll `qwen4_mix_down` and `qwen4_mix_up`.
   - Replace the 32-pass bit scan in `qwen4_topk_one` with a 4-pass 8-bit radix histogram search (16 barriers instead of 96, 4 reads of scores instead of 32).
   - Vectorize `qwen4_attend` with `ushort4` loads, and add GQA-shared KV sparse attention kernels (`qwen4_sparse_attention_gqa_pass` for prefill, and `qwen4_sparse_attention_gqa_split` plus `qwen4_sparse_attention_gqa_reduce` for decode) that load each KV head once into threadgroup memory for all 8 query heads.
5. Add `Device::new_shared_buffer_no_copy` wrapping page-aligned slices of mapped `fixed.safetensors`. In `GpuRunner::Impl::place`, return zero-copy GPU addresses for aligned BF16 tensors (8-byte aligned) and fall back to arena copies for unaligned or CPU-decoded buffers. Declare `FileMaps` before Metal buffers so the mapping always outlives the buffers.
6. Port opt-in cache-aware routing (ADR-057) and learned guess predictor support (ADR-064) to Qwen 4:
   - Add `qwen4_router_bonus` to rank experts by `logit + bonus` while keeping exact unmodified softmax probabilities as routing weights. Keep `cache_bonus = 0.0f` as the default so exact output stays unchanged unless `--cache-bonus <B>` is passed.
   - Load `<repack>/predictor.safetensors` (`layers.<l>.guess.weight`) when present, and rank next-layer guesses with the cache bonus on the CPU when `cache_bonus > 0`.

## Alternatives Considered

1. Enable `--cache-bonus 0.32` by default for Qwen 4 `generate` and `chat`. Deferred so greedy tests and comparisons keep exact routing by default until a Qwen 4 task quality benchmark runs (as ADR-059 did for DeepSeek-V4).
2. Change `fixed.safetensors` on disk to pad every tensor to 16 bytes. Rejected to keep existing repacks valid with no breaking format change. Every BF16 tensor in `fixed.safetensors` is already 8-byte aligned, which matches `ushort4` and `bfloat` kernel accesses.
3. Run argmax as a Metal kernel after `lm_head`. Rejected because NEON `argmax` on the CPU already takes 0.023 ms per token (down from 0.726 ms) with no extra GPU dispatch or synchronization.

## Consequences

Measurements ran on Apple M5 Pro (20 GPU cores, 18 CPU cores, 24 GB unified RAM, macOS 27.2.1, Xcode 27.3) with the `release` build on `qwen4-35b-a3b-fp8`, `--cache-gb 6`, `--effort off`, `--temperature 0`, 2,423-token prompt, and 64 generated tokens:

| Metric | Before (`c611913`) | After (exact router) | After (`--cache-bonus 0.32`) |
| --- | --- | --- | --- |
| Prefill speed | 341.2 tokens/s (7.101 s) | 520.7 tokens/s (4.654 s) | 523.3 tokens/s (4.630 s) |
| Decode speed | 18.0 tokens/s | 21.5 tokens/s | 25.2 tokens/s |
| Total wall time | 18.62 s | 8.46 s | 7.68 s |
| CPU time (user + sys) | 9.05 s (2.96 + 6.09) | 4.58 s (0.99 + 3.59) | 4.11 s (0.97 + 3.14) |
| Expert misses / SSD read | 6,575 / 81.42 GB | 6,224 / 78.34 GB | 4,351 / 71.73 GB |

On a zero-swap 5 GB cache short prompt (256 tokens), `--cache-bonus 0.32` raised decode from 19.3 to 25.0 tokens/s (+29.5%) and cut SSD reads from 87.44 GB to 50.22 GB (-42.6%). On a 256-token decode after the 2,423-token prompt (6 GB cache), prefill reached 523.6 tokens/s (4.628 s) and decode reached 25.2 tokens/s with 58.1% fewer misses.

A post-optimization `Time Profiler` capture (`profile` build, exact router) confirmed each CPU hotspot drop:

- `sample` signpost dropped from 46.47 ms (0.726 ms/token) to 1.45 ms (0.023 ms/token), 31.6x faster.
- `CommandQueue::wait_polling` inclusive samples dropped from 2,010 (43.8%) to 549 (15.9%), and `mach_continuous_time` dropped from 1,748 to 55 samples (-96.9%).
- `NgramTable` samples dropped from 265 to 92 (2.88x faster).
- `pass_prefetch` samples dropped from 44 to 27 (1.63x faster).
- Model load `_platform_memmove` dropped from 925 samples to 19 samples (-97.9%), cutting total load samples from 1,156 to 276.

The GQA attention kernel changes floating-point accumulation order relative to the per-head kernel, so open-ended greedy prompts can diverge on close token ties while matching the double-precision reference within 1e-5 in unit tests.
