# ADR-101: Gemma 4 shared server format, rolling prefix cache, and decode overlap

Date: 2026-12-14
Status: Accepted

## Context

ADR-100 established the Gemma 4 repack layout, Metal 4 kernels, and CLI runners for `google/gemma-4-26B-A4B-it`. Two gaps remained after ADR-100:

1. `macinfer serve` did not accept `"gemma4"` model folders. Users could not point Anthropic Messages, OpenAI Chat Completions, or OpenAI Responses clients at a local Gemma 4 server.
2. Profiling the ADR-100 Metal 4 decode loop on an Apple M5 Pro (24 GB unified memory, macOS 27.2.1 (26B131), Xcode 27.3 beta `27C5035i`, release build) showed three avoidable overheads:
   - Each decode layer waited for the current command buffer to finish before encoding the next segment. Non-SSD GPU idle time was 3.579 s over 128 greedy tokens (28.0 ms/token) and 4.942 s over 135 thinking tokens (36.6 ms/token).
   - Decode did not keep the GPU awake during SSD waits or wire an opt-in lookahead prefetcher.
   - `Sampler::sample` sorted all 262,144 Gemma 4 logits on every step when `top_p < 1.0`, because `final_logit_softcap = 30.0` keeps every softmax weight strictly positive.

## Decision

1. Add `src/server/gemma4/format.{hpp,cpp}` implementing `server::shared::ChatFormat` and `server::shared::OutputParser` on top of the shared server of ADR-095, and register `ModelFamily::Gemma4` in `src/server/catalog.cpp` and `macinfer serve`. This gives Gemma 4 the Anthropic Messages API (`POST /v1/messages`), OpenAI Chat Completions (`POST /v1/chat/completions`), OpenAI Responses (`POST /v1/responses`), `tool_choice` (including forced function calls via `instead_of()`), and `/macinfer/v1/` control routes with one shared server implementation.
2. Implement `generate::ModelState` on `gemma4::GpuRunner` with fixed-size rolling checkpoints (`save_rolling` and `restore_rolling`) for the 25 sliding-window KV rings and linear slice copies (`save_entries` and `restore_entries`) for the 5 global attention layers. Every checkpoint stores a constant byte size across all sequence positions so `StateSlots::save()` accepts checkpoints taken both below and above `sliding_window`.
3. Record `reusable_piece` in `Gemma4Rendered` right before the empty `<|channel>thought\n<channel|>` suffix when `enable_thinking` is false, and return its token count from `OutputParser::prompt_tokens_in_body()` so `AnswerMemory::find_after()` hashes the prefix before the suffix and splices prior turns cleanly.
4. Upgrade `gemma4::GpuRunner` decode to pre-encode and submit segment `L + 1` gated while segment `L` runs on the GPU (`encode_ahead`), reset `ParamArena` once per token, submit `gemma4_noop` on a secondary queue during SSD waits when `encode_ahead` is enabled (ADR-051), stream `fixed.safetensors` matrices directly into shared Metal buffers, and use the ADR-057 reader default (4 threads, 4 MiB chunks). Keep next-layer early-router prefetch (`experts::Prefetcher`) wired in `GpuRunner` as an opt-in (`options.prefetch = false` by default).
5. Use `std::ranges::partial_sort` of the top 256 logits in `Sampler::sample` when `top_p < 1.0`, falling back to sorting the tail only if cumulative probability stays below `top_p`. The result stays bit-identical to a full sort.

## Alternatives Considered

- Variable-size `save_rolling()` snapshots containing only `min(position, sliding_window)` rows. That caused `StateSlots::save()` to reject any checkpoint taken after the first turn grew past a prior position, breaking multi-turn prefix caching.
- Approximate top-k truncation before `top_p` in `Sampler::sample`. An exact top-256 `partial_sort` with a tail-sort fallback gives the same speedup on normal distributions while keeping exact top-p parity on flat distributions.
- Enabling next-layer early-router prefetch (`guesses = 8`) by default on Gemma 4 26B-A4B. Measured on the 128-token greedy benchmark, early-router recall on the pre-MLP residual was 66.2% (19,509 of 29,464 picks), raising hit rate from 76.5% to 86.3% and lowering measured SSD wait from 7.901 s to 7.093 s. However, each BF16 expert is 11.89 MB, so wrong guesses saturated the NVMe reader queue and raised GPU idle time from 10.520 s to 14.826 s, slowing decode from 9.2 tokens/s to 7.4 tokens/s. Keeping prefetch opt-in avoids this regression while preserving the mechanism for future quantized Gemma 4 checkpoints.
- Submitting `gemma4_noop` keep-awake pings without `encode_ahead` (no command buffer waiting at a gate on the main queue). That reproduced the undocumented ~90 ms Metal launch delay from ADR-051 and dropped decode to 1.1 tokens/s (110.922 s GPU idle). Guarding `awake_queue_` creation by `options.keep_gpu_awake && options.encode_ahead` eliminates the stall.
- Turning `keep_gpu_awake` off while keeping `encode_ahead` on. Without keep-awake pings, GPU idle rose from 10.520 s to 15.838 s and greedy decode fell from 9.2 tokens/s to 6.9 tokens/s.

## Consequences

- `macinfer serve` supports `google/gemma-4-26B-A4B-it` across Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses with thinking blocks, tool calls, prefix caching, and live expert cache inspection.
- Startup RAM drops by 1.48 GB during `embed_tokens.weight` upload because `FixedWeightUploader::bf16_matrix` reads directly into the Metal buffer.
- Release benchmark on Apple M5 Pro (24 GB unified memory, macOS 27.2.1 (26B131), Xcode 27.3 beta `27C5035i`), `google/gemma-4-26B-A4B-it` (`--context 2048`, 11.85 GB automatic cache, 996 slots):
  - 128-token greedy decode (`--temperature 0`, `"Explain how Mixture-of-Experts models work..."`):
    - Before (ADR-100): 9.0 tokens/s, 76.1% hit rate, SSD wait 7.887 s, GPU busy 4.579 s, GPU idle 11.466 s (non-SSD GPU idle 3.579 s, 28.0 ms/token).
    - After (`encode_ahead` + `keep_gpu_awake`, `prefetch = false`, 4 threads / 4 MiB reader): 9.2 tokens/s, 76.5% hit rate, SSD wait 7.901 s, GPU busy 5.319 s, GPU idle 10.520 s (non-SSD GPU idle 2.619 s, 20.5 ms/token, a 27% reduction in non-SSD GPU idle).
    - With `keep_gpu_awake = false` (`encode_ahead` only): 6.9 tokens/s (GPU idle 15.838 s).
    - With `prefetch = true` (`guesses = 8`): 7.4 tokens/s (86.3% hit rate, 66.2% recall, GPU idle 14.826 s).
  - 64-token default sampled decode (`--temperature 1.0 --top-p 0.95 --seed 42`, 262,144-token vocab): 8.1 tokens/s at 73.2% hit rate (SSD wait 5.017 s, GPU busy 2.657 s, total decode 7.9 s), confirming `Sampler::sample` `partial_sort` removes the full-vocabulary sort bottleneck.
