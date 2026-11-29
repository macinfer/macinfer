# ADR-073: The Inkling-2-Mini runner reads experts before the runs need them

Date: 2026-11-27
Status: Accepted

## Context

After ADR-072, if the expert cache holds only part of the experts, an Inkling-2-Mini token still waits for the SSD. With a fixed 4 GB cache on the M5 Pro, a token takes about 76 ms, and 41 ms of it are expert waits. With 8 GB, a token takes about 47 ms, and 14 ms of it are expert waits. The runner starts the reads of a layer run only after that run's router ran, and the GPU waits until they end.

The DeepSeek-V4 runner reads guessed experts early (ADR-049), and that made its decode 1.2 to 1.3 times as fast. The shared `Prefetcher` and `ExpertStore::prefetch()` can do the same for Inkling.

## Decision

1. The command buffer that runs the router of run r also runs the router of run r + 1 on the same expert input. That is one more BF16 product with the existing kernel, over 0.59 MB of router weights. The last run of a token has no next run. Run 0 has no guess, because the run before it belongs to another token.
2. The hand-off of run r first starts the reads of run r's misses. Then it ranks the guess as the route kernel does, by sigmoid(logit) plus the layer's bias. The CPU keeps a copy of each layer's bias for that. The shared `Prefetcher` starts the reads of the best guesses behind the misses. They read while run r waits and while the GPU runs the next command buffer.
3. The store keeps the slots of one step, 8, out of reach of the guesses. The fewest slots that the memory watch keeps grow by the same 8.
4. A loop layer runs three times per token. The prefetcher keeps one guess per layer, so each run of a layer replaces the guess of its run before.
5. The runner guesses 6 experts per run by default (`kDefaultGuesses`). `GpuRunnerOptions::prefetch_guesses` changes the count, and `prefetch` turns it off. `chat`, `generate` and `bench_inkling2_decode` take `--no-prefetch` and `--prefetch-guesses`. The benchmark prints the guesses' recall, the part of the real choices that a guess found, and what the store did with the guessed reads.

## Alternatives Considered

- 4 guesses, the DeepSeek-V4 default. With a 4 GB cache they decoded 8% slower than 6.
- 8 guesses, all experts of a step. They decoded 2% faster than 6 with a 4 GB cache and 0.7% faster with 8 GB. They read about 13% more from the SSD with 4 GB, and their runs spread more, from 67 to 98 ms. On a Mac with 16 GB the SSD is the limit, so the extra reads cost more there.
- A guess for run 0 from the last run of the token before. That run reads another token's state, and the guess was not tried.
- Turn prefetch off if the cache holds most experts. With the automatic cache, prefetch made no clear difference in either direction (below). One behavior for every cache size is simpler.

## Consequences

The runs used the M5 Pro on 2026-11-27, with Xcode 27.3 beta 2 and the release build. Each run of `bench_inkling2_decode` read a prompt of 64 tokens and then decoded 128 tokens greedily. "Main" is the build of ADR-072, without prefetch. The fixed caches used `--fixed-cache`, so that no shrink changed the cache.

- All runs gave the same tokens, checksum 2c9d302438556e6e. `Inkling2Gpu.PrefetchGivesTheSameBits` gets the same logits bits with and without prefetch. The real-weight gate keeps its cosine of 1 - 2.07e-12 to the CPU reference.
- Three rounds in turns, in ms per token. "New, 4" is this build with 4 guesses:

| Cache | Main | New, 4 guesses | New, `--no-prefetch` |
| --- | --- | --- | --- |
| 4 GB | 75.77 / 76.11 / 77.92 | 67.95 / 68.72 / 69.18 | 75.57 / 76.17 / 77.09 |
| 8 GB | 47.35 / 49.61 / 47.28 | 45.64 / 45.79 / 45.71 | 47.42 / 48.49 / 47.17 |

- The count of guesses. The table gives the median of 5 runs for 4, 6 and 8 guesses, and the mean of 2 runs for 2 and 12:

| Guesses | Recall | SSD per token, 4 GB | ms per token, 4 GB | SSD per token, 8 GB | ms per token, 8 GB |
| --- | --- | --- | --- | --- | --- |
| 2 | 23.5% | 529 MB | 75.98 | 133 MB | 46.82 |
| 4 | 43.4% | 577 MB | 74.39 | 161 MB | 45.94 |
| 6 | 58.8% | 657 MB | 68.96 | 216 MB | 43.99 |
| 8 | 69.6% | 745 MB | 67.62 | 294 MB | 43.69 |
| 12 | 81.2% | 890 MB | 69.40 | 463 MB | 44.24 |

- With 6 guesses, decode takes 68.96 instead of 76.11 ms per token with 4 GB, 1.10 times as fast. With 8 GB it takes 43.99 instead of 47.35 ms, 1.08 times as fast.
- The prompt reads into an empty cache, so it gains more. With 6 guesses and 4 GB, it read 13.9 to 14.3 tokens/s in 4 of 5 runs and 11.5 in one. Main read 12.5 to 12.9. With 8 GB it read 17.8 to 18.3 tokens/s, against 15.6 to 15.8.
- Prefetch adds no GPU time that shows: the GPU was busy 27.6 ms per token with 4 GB in both builds.
- Without prefetch, the new build keeps main's speed. Its decode is in the table above. In 4 rounds each, a prompt of 128 tokens with 8 GB took 7.07 to 7.10 s on the new build. On main it took 7.07 to 7.19 s.
- With the default automatic cache and the memory watch, the usual apps open, 3 rounds: 24.53 / 25.95 / 27.58 tokens/s with prefetch and 26.26 / 16.84 / 26.51 without. The cache missed only 1.2 to 1.6% of the experts, and the 0 to 3 shrinks per run moved the speed more than prefetch. Prefetch read 58 to 77 MB per token from the SSD instead of 25 to 43 MB.
- With 6 guesses and a 4 GB cache, the expert waits still take about 35 of the 69 ms of a token. Next: two slot sizes in a cache of Inkling's own, and prompt passes. With two sizes, an NVFP4 expert no longer fills a slot of the MXFP8 size.
