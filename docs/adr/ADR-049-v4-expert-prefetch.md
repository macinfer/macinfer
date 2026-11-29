# ADR-049: The V4 runner reads experts before the layers need them

Date: 2026-11-22
Status: Accepted

## Context

After ADR-048, a DeepSeek-V4-Flash token takes 174 to 188 ms with an 8 GB expert cache on the M5 Pro. About 100 ms of it waits for expert reads. The runner starts the reads of a layer only after the router of that layer ran, and the GPU waits until they end. The gpt-oss runner already reads guessed experts early (ADR-026). Its expert store can start reads while the acquisition of a step is open.

## Decision

1. The hash layers pick their experts from `tid2eid` by token ID. These are layers 0 to 2 of V4-Flash. When `forward()` gets a token, the runner reads the token's rows of `tid2eid` from `fixed.safetensors` and starts the reads of those experts. They load while the GPU computes the attention of the first layers.
2. Each scored layer L + 1 gets a guess. The command buffer of layer L also runs the router of layer L + 1 on the router input of layer L. That is one more `matvec_bf16` per layer, over 2 MB of BF16 weights. The CPU turns its logits into the router's ranking score: the score function, plus the bias of layer L + 1. The runner keeps a copy of the biases for that.
3. The hand-off of layer L calls `begin_acquire()` for the experts of the layer. Then the `Prefetcher` starts the reads of the best guesses for layer L + 1, behind those misses. Then the hand-off waits with `wait_any()`. The guesses read while layer L waits, and while the GPU runs the next command buffer.
4. The store keeps one step of slots out of reach of the prefetches, as in the gpt-oss runner. So the next acquisition always finds its slots.
5. The runner guesses 4 experts per scored layer by default, and at most `experts_per_token`. `GpuRunnerOptions::prefetch_guesses` and `bench_v4_decode --prefetch-guesses` change the count. `--no-prefetch` turns prefetch off.

## Alternatives Considered

- One guess per expert of a step, 6 for V4-Flash, as in the gpt-oss runner. The guesses then find 74% of the experts instead of 58%. But the decode waits for the SSD, and the 5th and 6th guesses are wrong more often. Each wrong guess costs a whole expert read. With a 4 GB cache, 6 guesses decode 8% slower than 4.
- Guesses two layers ahead. For gpt-oss, depth 2 was always worse (ADR-027). Not tried for V4.
- An acquisition of the hash layers' experts at the start of the token, which marks them in use. A prefetch starts the reads as early. If the store is short of slots, it can evict a prefetched expert before use. With hundreds of slots, that is rare.

## Consequences

Measured on 2026-11-22 on the M5 Pro on battery, with Xcode 27.3 beta 2, release build. The prompt has 64 tokens, and the run generates 64 tokens greedily. Two rounds with an 8 GB cache, one with 4 GB:

| Cache | Prefetch | Per token | Decode | Expert wait | Misses | SSD reads per token | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 GB | off | 180.6 / 189.8 ms | 5.54 / 5.27 tokens/s | 99.1 / 100.5 ms | 35.9% | 1.24 GB | |
| 8 GB | 4 guesses | 144.1 / 143.5 ms | 6.94 / 6.96 tokens/s | 71.2 / 71.3 ms | 19.6% | 1.48 GB | 57.6% |
| 8 GB | 6 guesses | 145.0 / 144.7 ms | 6.89 / 6.91 tokens/s | 72.8 / 72.8 ms | 15.2% | 1.80 GB | 74.0% |
| 4 GB | off | 234.2 ms | 4.27 tokens/s | 147.3 ms | 55.1% | 1.90 GB | |
| 4 GB | 4 guesses | 182.9 ms | 5.47 tokens/s | 109.1 ms | 29.9% | 2.26 GB | 57.6% |
| 4 GB | 6 guesses | 198.5 ms | 5.04 tokens/s | 121.3 ms | 25.0% | 2.68 GB | 74.0% |

Later the same evening on the adapter, again with the Mac to itself:

| Cache | Prefetch | Per token | Decode | Expert wait |
| --- | --- | --- | --- | --- |
| 8 GB | off | 171.2 / 170.3 ms | 5.84 / 5.87 tokens/s | 97 ms |
| 8 GB | 4 guesses | 140.5 / 139.5 ms | 7.11 / 7.17 tokens/s | 72 ms |
| 4 GB | off | 225.8 ms | 4.43 tokens/s | 145 ms |
| 4 GB | 4 guesses | 188.3 ms | 5.31 tokens/s | 108 ms |
| automatic, 9.10 GB | 4 guesses | 136.1 ms | 7.35 tokens/s | 65 ms |

- Prefetch with 4 guesses decodes 1.2 times as fast on the adapter, at both cache sizes. On battery the gain is about 1.3 times, because the runs without prefetch are slower there.
- The logits are the same bits with and without prefetch (`DeepseekV4Gpu.PrefetchGivesTheSameBits`). Prefetch only moves reads earlier.
- With prefetch, the decode is close to the time of its SSD reads. With 8 GB, 1.48 GB at about 12.7 GB/s takes about 116 ms of the 144 ms of a token. Further gains need fewer bytes from the SSD: fewer wrong guesses, a bigger cache, or better guesses.
- With prefetch, two lines of `bench_v4_decode` lose their meaning. "SSD GB/s during the waits" no longer gives the SSD speed, because reads also run outside the waits. The performance model counts only the misses as SSD reads and adds no overlap, so its share of 60 to 62% compares nothing.
- Outside the expert waits, the GPU is still idle about 18 ms per token, in the 44 gaps between command buffers.
- On the same day, another Claude session ran the gpt-oss model tests next to a first sweep of the guess count. The Mac swapped 6 GB, so those runs are left out. The runs above had the Mac to themselves.
