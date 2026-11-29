# ADR-012: Record routing traces, replay them, and halve expert scores every 8 tokens

Date: 2026-11-16
Status: Accepted

## Context

On the M1 Pro with a 4 GB expert cache, the wait for experts is the largest cost of a decode step: about 50 ms of 110 to 130 ms per token. Each test of a cache or prefetch setting took a 45-second run, and runs on this Mac vary by 5 to 10%. The cache simulator replayed only synthetic Zipf routing and did not model prefetch. The cache policy's halving period (1,000 tokens) and rebalance period (256 tokens) came from the design document, not from measurements.

A cold measurement also corrected the SSD speed. First, `msync` with `MS_INVALIDATE` dropped `experts.bin` from the macOS file cache, and `mincore` showed 0% cached. Then `bench_ssd_read` read 4.1 GB/s with 1 read in flight and 6.1 GB/s with 4 to 8. The earlier 4.2 to 4.4 GB/s came from another file. At 6.1 GB/s the 0.48 GB that a token reads take about 78 ms. So the wait is not only SSD bandwidth. Until the router of a layer has run, the reads that the layer needs cannot start.

## Decision

1. `macinfer generate --cpu --trace <file>` writes one JSON line per token (`experts/routing_trace`). It holds the experts that each layer picked, and the guess rankings one and two layers ahead: the top 8 experts of the early router and their softmax probabilities. When the runner traces, one extra router product per layer gives the ranking two layers ahead.
2. `experts/cache_simulator` replays traces through the real `ExpertTable` and `CachePolicy`. It follows the expert store's rules in the runner's order: guesses before a layer's `acquire()`, never in the reserved slots, then hits, wrong guesses and misses. A guess stays loading, so it cannot be evicted, until its layer comes. Wrong guesses are either all read or all cancelled, and a real run lies between the two. `bench_cache_hit_rate` uses it, for one or several traces.
3. The cache policy halves the expert scores every 8 tokens (was 1,000), and moves one quota slot every 64 tokens (was 256).
4. Prefetch keeps 4 guesses, one layer ahead.

The replay matches real runs with the same settings (4 GB cache, 301 slots, 4 guesses):

| Trace | Counter | Real run | Replay, wrong guesses read | Replay, wrong guesses cancelled |
| --- | --- | --- | --- | --- |
| `p32.txt`, 354 tokens | Misses | 3,331 | 3,438 | 3,402 |
| | Guesses used | 7,392 | 7,393 | 7,339 |
| | Read from the SSD | 163.5 GB | 172.9 GB | 142.4 GB |
| `p1024.txt`, 1,346 tokens | Misses | 10,084 | 10,353 | 10,262 |
| | Guesses used | 19,573 | 19,463 | 19,268 |
| | Read from the SSD | 472.3 GB | 493.9 GB | 391.4 GB |

The sweeps used two to four traces: `p32.txt`, `p1024.txt`, a C++ coding prompt and an Italian story, 2,671 tokens in all. The Italian story was left out of the choice of the policy, as a check. Per token, at 4 GB:

| Setting | Misses | Reads |
| --- | --- | --- |
| No prefetch | 20.0 | 20.0 |
| 3 guesses | 10.5 | 22.2 to 24.3 |
| 4 guesses (kept) | 8.1 | 23.7 to 29.6 |
| 5 guesses | 7.9 | 25.2 to 38.7 |
| 8 guesses | 10.9 | 31.1 to 78.2 |
| 4 guesses, two layers ahead | 10.6 | 23.9 to 32.4 |
| 4 guesses, halving every 8 tokens, rebalance every 64 | 6.3 | 19.1 to 24.6 |

The top 4 guesses one layer ahead hold 84% of the experts that a layer picks, and the top 8 hold 97%. Two layers ahead, the top 4 hold 77%.

Halving periods from 4 to 16 tokens all gave 6.0 to 6.4 misses per token, against 8.2 at 1,000. On the Italian story, the new policy cut misses from 4.33 to 3.47 per token, and reads by 19 to 20%.

Real runs, cold file cache, the old and the new binary alternating:

| Prompt | Policy | Decode tokens/s | Misses | Read from the SSD | Expert wait ms/token |
| --- | --- | --- | --- | --- | --- |
| `p32.txt`, 256 new tokens | Halving 1,000, rebalance 256 | 9.0 and 8.9 | 3,322 and 3,328 | 162.6 and 163.1 GB | 53.5 and 52.7 |
| | Halving 8, rebalance 64 | 10.2 and 10.5 | 2,497 and 2,495 | 124.9 GB | 41.6 and 39.6 |
| Italian story, 384 new tokens | Halving 1,000, rebalance 256 | 13.3 | 2,056 | 101.1 GB | 19.8 |
| | Halving 8, rebalance 64 | 14.1 | 1,691 | 82.9 GB | 14.8 |

The answers are the same, byte for byte: the policy only changes which experts stay in RAM.

## Alternatives Considered

- Tune with full runs only. Each point takes 45 seconds, and the noise between runs is as large as many of the effects.
- Guess two layers ahead. The guesses are worse, and the replay shows more misses at every guess count. The replay has no clock, so it cannot show the gain of a longer lead time. Not tried in real runs.
- A probability floor for guesses. It lands between 3 and 4 guesses and is not better than 4 guesses.
- 5 guesses. 2% fewer misses than 4, for 7 to 31% more reads.
- A larger cache. It is the strongest lever: 6 GB halves both misses and reads in the replay (3.75 misses and 10.3 to 13.2 reads per token). But this 16 GB Mac already holds 3.3 GB in swap with a 4 GB cache. Its GPU working set is 12.7 GB, 79% of the RAM. At the same share, a 24 GB Mac gives about 19 GB. That holds all 10.2 GB of gpt-oss-20b experts and the 3.6 GB of fixed weights.

## Consequences

- Decode of `p32.txt` is 15% faster (10.2 and 10.5 against 9.0 and 8.9 tokens/s), and the held-out Italian story 6% faster. The SSD bytes drop by 23% and 18%.
- An expert's score now counts mostly its uses of the last few dozen tokens. Scores saved for a warm start describe the end of the last run.
- These values fit gpt-oss-20b. V4-Flash has 256 experts per layer and other routing, so milestone 0's trace must tune them again. They stay settings in `CachePolicyConfig`.
- Traces live in `bench/results/traces/`, which git ignores. `bench/README.md` has the commands to record them again.
- New tests check the trace format, the trace that a runner writes, and the replay on small hand-made traces.
