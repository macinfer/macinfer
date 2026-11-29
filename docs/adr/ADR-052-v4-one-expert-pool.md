# ADR-052: The V4 runner keeps its experts in one pool

Date: 2026-11-23
Status: Accepted

## Context

After ADR-051, the SSD reads set the speed of the DeepSeek-V4-Flash decode. With an 8 GB expert cache on the M5 Pro, a token reads 1.47 GB, about 110 expert records. About 50 of them are misses. The other 60 are prefetch reads, and about 12 of those are evicted before any use: wasted reads.

The replay of ADR-050 compared the cache layouts on gpt-oss-20b traces. With prefetch, one pool for all layers had 19 to 34% fewer misses than a quota of slots per layer. ADR-050 kept the quotas until a run of a GPU runner with prefetch measured one pool.

## Decision

1. The V4 runner keeps the experts of all layers in one pool: `GpuRunnerOptions::cache_policy` has `shared_pool = true` by default. A miss or a guess takes a free slot, or else the expert with the lowest score of any layer. The scores still halve every 8 tokens (ADR-012).
2. `bench_v4_decode --layer-quotas` gives each layer its quota again, for comparisons.
3. Prefetch keeps 4 guesses per scored layer, the top 4 of the early router (ADR-049).
4. The gpt-oss runners keep the quotas per layer. This run does not measure them.

## Alternatives Considered

- 3 guesses per scored layer. The wasted reads fall by half, from 11.8 to 5.8 per token with 8 GB, and a token reads 1.36 GB instead of 1.47 GB. But the recall falls from 57.6 to 45.7%, so more experts are misses that the GPU waits for. With 8 GB, the decode took 135 ms per token instead of 132 ms. With 4 GB, it took 174.4 ms, the same as with 4 guesses.
- A guess rule with a score margin. A dump of 4,992 guess rounds from 128 generated tokens gave the precision of each rank of the early router: 96, 89, 81, 68, 54 and 40% for ranks 1 to 6. The best rule always takes the top 3. If the ranking score of rank 4, 5 or 6 is more than 0.1 above the score of rank 7, it takes that rank too. Against the top 4, it finds 56.9% of the experts instead of 55.5%, with 0.62 wrong guesses per layer instead of 0.67. That saves about one read per token. One prompt is not enough to set a threshold for so small a gain.
- LRU eviction. ADR-050 found that the scores evict better in the same pool layout. Not tried on V4.

## Consequences

The runs used the M5 Pro on the adapter on 2026-11-23, with Xcode 27.3 beta 2 and the release build. They had encode ahead and the empty kernels of ADR-051, and 4 guesses. The prompt has 64 tokens, and the run generates 64 tokens greedily. Two rounds each:

| Cache | Layout | Per token | Decode | SSD reads per token | Misses | Evicted unused per token |
| --- | --- | --- | --- | --- | --- | --- |
| 8 GB | quotas | 133 / 133 ms | 7.54 / 7.52 tokens/s | 1.47 GB | 19.6% | 11.8 |
| 8 GB | one pool | 130 / 130 ms | 7.68 / 7.68 tokens/s | 1.44 GB | 18.7% | 12.2 |
| 4 GB | quotas | 175 / 174 ms | 5.73 / 5.73 tokens/s | 2.22 GB | 29.9% | 12.3 |
| 4 GB | one pool | 162 / 170 ms | 6.19 / 5.89 tokens/s | 2.03 GB | 25.9% | 12.8 to 13.1 |
| automatic, 9.10 GB | quotas | 127 / 127 ms | 7.90 / 7.90 tokens/s | 1.35 GB | 17.9% | 11.5 |
| automatic, 9.10 GB | one pool | 126 / 126 ms | 7.95 / 7.95 tokens/s | 1.34 GB | 17.5% | 11.6 to 11.7 |

- One pool decodes 1.02 times as fast with 8 GB and 1.03 to 1.08 times as fast with 4 GB. With the automatic cache, the gain is under 1%.
- The gain comes from fewer misses, not from fewer wasted reads. The wasted reads stay at about 12 per token, about 160 MB. With 4 GB, one pool reads 9% fewer bytes per token.
- At 4 GB a layer has about 7 slots of its quota, next to 6 experts in use and 4 guesses. In one pool, a guess evicts the weakest expert of any layer instead of an expert of its own layer. That is probably why the small cache gains the most, as the replay of ADR-050 suggested for gpt-oss.
- The cache policy only decides which experts stay in RAM. The logits are the same bits in both layouts (`DeepseekV4Gpu.OnePoolGivesTheSameBits`), and every run generated the same tokens.
- Since the start of ADR-051, an 8 GB token went from 144 ms to 130 ms. A 4 GB token went from 190 to 199 ms to 162 to 170 ms.
