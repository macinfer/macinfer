# ADR-050: Replay LRU and one-pool baselines, and keep the score eviction

Date: 2026-11-21
Status: Accepted

## Context

The cache policy of ADR-012 has two parts. Each expert has a score: each use adds 1, and all scores halve every 8 tokens. Each layer has a quota of slots, and one slot moves every 64 tokens to the layer with the most misses. ADR-012 and the tuning of milestone 6 (ADR-027) compared settings of this policy with each other, but never with a standard policy.

LRU (least recently used) is the standard policy. It evicts the expert whose last use is the oldest. FreeToken, an MoE engine for PCs (github.com/FlashML-org/FreeToken), keeps its expert cache with LRU in one pool for all layers, and it does not prefetch. Its documentation reports that gpt-oss-20b misses about 55% of the expert lookups with LRU, when the cache holds 12.5 to 17.5% of the experts. Its prompts are not ours, so that number cannot show whether the MacInfer policy is better.

## Decision

1. `CachePolicyConfig` gets two settings for baselines. They change only `choose_slot`, the choice of a slot for a miss or a guess.
   - `eviction = Eviction::Lru` evicts the expert whose last lookup is the oldest, not the expert with the lowest score. A prefetch load is not a use: a guess keeps the number of its last lookup, or 0 when it never had one.
   - `shared_pool = true` puts all layers in one pool. A miss takes a free slot, else the weakest expert of any layer, and the quotas play no part in that choice.
   - The scores, the quota moves and the warm start stay as they are. The defaults are the engine's policy, so the engine does not change.
2. `bench_cache_hit_rate` gets `--eviction lru` and `--shared-pool`. With both, it replays the expert cache of FreeToken. `--acquire-first` replays the order of the GPU runners: a layer takes its experts before its guesses for the next layer start. `bench_cache_policy` times the policy alone, as the expert store calls it.
3. The engine keeps the score eviction. In the same pool layout, LRU has more misses than the scores at every cache size from 1.8 to 4 GB, with and without prefetch.
4. The engine keeps the quotas per layer for now. A run of the GPU runner with prefetch (ADR-026) must measure one pool with the scores first. With 4 guesses in the GPU runners' order, one pool has 19 to 34% fewer misses in the replay from 1.8 to 4 GB.

## Alternatives Considered

- LRU as the engine's policy. Without prefetch, LRU in one pool has 14 to 26% more misses than the engine's policy from 1.8 to 4 GB. With prefetch, it has 11 to 25% fewer misses than the engine's policy and 1 to 5% more reads. But the scores in one pool have fewer misses and fewer reads than LRU in one pool at every size. So that gain comes from the one pool, not from LRU.
- One pool as the default now. The replay favors it with prefetch, but a default changes only after real runs, before and after. Without prefetch, the quotas have 2 to 5% fewer misses from 1.8 to 4 GB. At 1.27 GB and at 6 GB, one pool has fewer misses also without prefetch.
- The slot split of FreeToken from a recorded profile (`--moe-cache-split`). It fixes each pool's slots before the run. The MacInfer quotas already move during the run, so the baseline does not copy it.

## Consequences

The replay uses the four traces of ADR-012: `p32.txt`, `p1024.txt`, a C++ coding prompt and an Italian story, 2,671 tokens in all. 1,395 of them are prompt tokens. The replay runs them one per step, but both runners read a prompt in passes (ADR-016, ADR-031). One expert record has 13,254,656 bytes, and gpt-oss-20b has 768 experts. The release and the debug builds give the same counts. Misses per token, with the miss rate, and no prefetch:

| Slots | Cache | Share of experts | Scores, quotas (engine) | Scores, one pool | LRU, quotas | LRU, one pool (FreeToken) |
| --- | --- | --- | --- | --- | --- | --- |
| 96 | 1.27 GB | 12.5% | 53.61 (55.8%) | 52.55 (54.7%) | 55.55 (57.9%) | 52.85 (55.0%) |
| 134 | 1.78 GB | 17.4% | 41.55 (43.3%) | 42.37 (44.1%) | 45.16 (47.0%) | 51.54 (53.7%) |
| 150 | 1.99 GB | 19.5% | 37.57 (39.1%) | 38.66 (40.3%) | 41.20 (42.9%) | 47.38 (49.4%) |
| 226 | 3.00 GB | 29.4% | 23.73 (24.7%) | 24.87 (25.9%) | 26.48 (27.6%) | 28.23 (29.4%) |
| 301 | 3.99 GB | 39.2% | 15.52 (16.2%) | 15.82 (16.5%) | 17.25 (18.0%) | 17.77 (18.5%) |
| 452 | 5.99 GB | 58.9% | 6.43 (6.7%) | 5.55 (5.8%) | 6.94 (7.2%) | 5.84 (6.1%) |

The second table uses the prefetch of both runners: 4 guesses one layer ahead (ADR-006, ADR-026). The replay places the guesses for the next layer before a layer takes its experts, as the CPU runner does. The table gives misses and reads per token, and a read is a miss or a guess:

| Slots | Cache | Scores, quotas (engine) | Scores, one pool | LRU, quotas | LRU, one pool |
| --- | --- | --- | --- | --- | --- |
| 96 | 1.27 GB | 23.96, 81.94 | 12.92, 64.34 | 27.54, 89.47 | 44.50, 97.58 |
| 134 | 1.78 GB | 16.53, 61.48 | 11.11, 52.77 | 19.06, 68.05 | 12.43, 62.35 |
| 150 | 1.99 GB | 14.68, 55.31 | 10.38, 48.49 | 16.09, 60.83 | 12.12, 58.19 |
| 226 | 3.00 GB | 8.98, 34.68 | 7.17, 32.34 | 9.71, 38.11 | 7.72, 35.90 |
| 301 | 3.99 GB | 5.78, 22.52 | 4.75, 21.33 | 6.21, 24.58 | 5.15, 23.33 |
| 452 | 5.99 GB | 2.42, 9.34 | 1.72, 8.00 | 2.61, 9.89 | 1.79, 8.31 |

The third table replays the same prefetch in the order of the GPU runners (`--acquire-first`). A layer takes its experts first, then its guesses for the next layer start. Misses and reads per token:

| Slots | Cache | Scores, quotas (engine) | Scores, one pool | LRU, quotas | LRU, one pool |
| --- | --- | --- | --- | --- | --- |
| 96 | 1.27 GB | 24.04, 82.05 | 12.80, 64.21 | 27.54, 89.47 | 28.73, 86.69 |
| 134 | 1.78 GB | 16.53, 61.47 | 10.97, 52.63 | 19.06, 68.05 | 12.26, 62.21 |
| 150 | 1.99 GB | 14.68, 55.31 | 10.23, 48.35 | 16.09, 60.83 | 11.58, 57.82 |
| 226 | 3.00 GB | 8.98, 34.68 | 7.07, 32.24 | 9.71, 38.11 | 7.50, 35.73 |
| 301 | 3.99 GB | 5.78, 22.52 | 4.68, 21.25 | 6.21, 24.58 | 5.03, 23.24 |
| 452 | 5.99 GB | 2.42, 9.34 | 1.71, 7.99 | 2.61, 9.89 | 1.77, 8.29 |

- The LRU baseline in one pool misses 55.0% at 12.5% of the experts and 53.7% at 17.4%. Without the prompt tokens it misses 52.0% and 50.1%. For those numbers, each trace replayed alone, with `--warmup` set to its prompt length. FreeToken reports 55% for gpt-oss-20b. So the baseline is close to the FreeToken cache, on other prompts.
- Without prefetch, the engine's policy has the fewest misses of the four from 1.8 to 4 GB. The FreeToken baseline has 26% more misses at 2 GB, 19% more at 3 GB and 14% more at 4 GB. At 2 GB on the M5 Pro, the 9.8 extra misses per token are 0.13 GB. At the 11.5 GB/s of ADR-024, that is about 11 ms more wait per token, an estimate from the replay.
- Outside that range the result changes. At 1.27 GB and at 6 GB, one pool with the scores has the fewest misses without prefetch, and the engine's policy misses more than the FreeToken baseline.
- With prefetch, one pool with the scores has the fewest misses and reads at every size, in both orders. From 1.8 to 4 GB it has 18 to 33% fewer misses and 5 to 14% fewer reads than the engine's policy in the CPU runner's order. In the GPU runners' order it has 19 to 34% fewer misses and 6 to 14% fewer reads. ADR-027 found that at 2 GB the SSD bytes set the speed of the GPU runner. At 150 slots, one pool reads 13% fewer experts per token in the GPU runners' order.
- The order changes the quotas by at most 0.1 misses per token, because a guess evicts within its own layer. In one pool, the GPU runners' order has up to 5% fewer misses from 1.8 to 6 GB. At 1.27 GB, LRU in one pool has 35% fewer misses in that order. In the CPU runner's order, its guesses evict the experts that the current layer is about to use.
- The replay keeps a guess loading, so not evictable, until its layer comes. In the CPU runner, the guesses for layer l + 2 start before layer l + 1 takes its experts. A guess for layer l + 1 whose read has ended can be evicted at that point. In one pool that happens more often, so the CPU-order numbers can give one pool too few misses for the CPU runner. The GPU runners use a guess at the next hand-off, so this limit does not apply to them.
- The gain of one pool with prefetch holds on each trace alone. At 2 GB it cuts the misses by 30% on `p32.txt` and on `p1024.txt`, 28% on the coding prompt and 25% on the Italian story. ADR-012 kept that story out of its choice.
- The cause is probably the quota of a layer next to its guesses. At 2 GB a layer holds about 6 slots, and its 4 guesses must fit into them next to the experts that it uses. In one pool, a guess evicts the weakest expert of any layer. The quotas move one slot every 64 tokens, which is slow for this. The replay cannot prove the cause.
- The baselines do not slow down the engine's path. `bench_cache_policy` times the policy alone, on the M5 Pro on the power adapter, with Xcode 27.3 beta 2. A first version compared each expert through one helper for both rules. That made the policy 3 to 4% slower for the gpt-oss-20b shapes. The default scan now compares the float scores directly. It is as fast as before the baselines, and it makes the same choices. On the DeepSeek-V4-Flash shapes, builds differ by up to 3% from code layout alone.
- A later ADR can add the offline optimum as a third baseline: Belady's rule, which evicts the expert whose next use is the furthest away. It shows how many misses no policy can avoid.
