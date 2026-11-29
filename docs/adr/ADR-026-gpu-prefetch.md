# ADR-026: The GPU runner prefetches the next layer at each hand-off

Date: 2026-11-21
Status: Accepted

## Context

Milestone 6 adds the cache policy and prefetch to the GPU runner. Its exit has two parts:

- The miss rate of a real run is within 5 points of the trace simulator's.
- Prefetch cuts the SSD wait per token by half.

Until now the GPU runner did not prefetch (ADR-024). With a cache that cannot hold every expert, it hands off to the CPU after each router. The CPU then gets the layer's experts from the expert store and waits for every miss. A read of a miss can start only after its router has run. For gpt-oss-20b on the M5 Pro, the decode waited 40 ms per token with a 2 GB cache and 16 ms with 4 GB.

The CPU runner already prefetches (ADR-006, ADR-008, ADR-012, ADR-013). The router of layer L + 1 runs early on the hidden state of layer L. The reads of its top experts start before layer L + 1 needs them. The store gives the reads that a step needs priority over the guesses, and cancels a queued guess that the real choice proves wrong.

On the GPU runner, the early router runs inside the GPU segment that ends with the router of layer L. So the CPU sees the guesses for layer L + 1 at the same hand-off as the real choice of layer L. The store had one rule against that order (ADR-013): `prefetch()` did nothing while an acquisition was open.

## Decision

1. At the hand-off of layer L, the CPU does four things in this order:
   - `begin_acquire()` marks the layer's experts in use, queues the reads of its misses and returns at once.
   - The prefetcher takes the top guesses for layer L + 1 from the early router's scores and queues their reads. If a read of a step waits, the reader takes that read first (ADR-006).
   - `wait_any()` waits until every expert of layer L is in RAM.
   - The CPU writes the product tables and opens the gate of the next segment (ADR-021).
   So the guesses read while layer L waits, and while the GPU runs the next segment.
2. The store marks the experts of a step in use from `begin_acquire()` on, and the end of a read keeps the mark. So `prefetch()` can run while an acquisition is open, and a guess never evicts an expert that the open step needs. This replaces the rule of ADR-013. It came in its own commit, with a test that fails without it.
3. The runner guesses as many experts per layer as a token uses, 4 for gpt-oss-20b, one layer ahead, as the CPU runner does. One step of slots stays out of the guesses' reach (`prefetch_reserve`). `--prefetch-guesses` and `--no-prefetch` of `macinfer generate` now work for the GPU runner too. `GpuRunnerOptions` and `bench_decode` have the same two settings.
4. With every expert in RAM, the runner takes the resident path (ADR-023), and nothing is prefetched. That path skips the early routers, unless it writes a trace (ADR-025).
5. `bench_decode` prints the slot count, the miss rate and the SSD speed over the whole run. With prefetch it also prints the guess counters and the recall. The read speed during the waits (ADR-024) is printed only without prefetch, because only then does the decode wait for every read.

## Alternatives Considered

- Guess before the acquisition, as the CPU runner does. Then the reads of the misses of layer L can wait behind guess chunks that already run. Not measured: the order of item 1 puts the reads that a step needs first at no cost.
- Guess two layers ahead. The guesses get more lead time, but the replays of ADR-012 found more misses at every guess count. With the GPU runner's short segments, the lead time matters more. Milestone 6 tries it in its tuning step.
- Compute the experts in RAM while the others load (ADR-013). On the GPU, the expert math of a layer takes about 0.2 ms for gpt-oss-20b, so the gain is small. It stays open until the tuning step shows what is left of the wait.

## Consequences

Measured on 2026-11-21 on the M5 Pro, with gpt-oss-20b and Xcode 27.3 beta 2. `bench_decode`, 128 tokens, three pairs of runs, without and with prefetch alternating. The Mac ran on battery power.

| Cache | Prefetch | Tokens/s | Misses per token | Miss rate | SSD per token | Expert wait per token | GPU busy per token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 GB, 150 slots | Off | 12.4 | 35.1 | 36.5% | 0.465 GB | 40.1 ms | 33.8 to 34.1 ms |
| 2 GB, 150 slots | 4 guesses | 14.9 to 16.6 | 15.3 | 16.0% | 0.654 to 0.661 GB | 27.6 to 34.2 ms | 27.9 to 28.2 ms |
| 4 GB, 301 slots | Off | 28.4 to 29.2 | 12.9 | 13.5% | 0.171 GB | 15.7 ms | 16.3 to 17.2 ms |
| 4 GB, 301 slots | 4 guesses | 33.1 to 33.3 | 6.0 | 6.2% | 0.240 GB | 11.8 to 12.0 ms | 15.5 to 15.8 ms |

With prefetch, the guesses found 79.8% of the experts that the layers picked. At 2 GB, 74% of the guess reads were used, and 7 guesses per token were evicted unused. At 4 GB, 64% were used.

The two parts of the exit, after this step:

- The miss rate holds. The replay of each run's own trace (ADR-025) uses the run's slot count. It gives 15.9 to 16.1% at 2 GB, against 16.0% in the run. At 4 GB it gives 6.2 to 6.3%, against 6.2%. The SSD bytes of each run lie between the replay's two bounds: every wrong guess read, or every wrong guess cancelled. The simulator guesses before it acquires, and the GPU runner after. That changes no miss measurably here.
- The SSD wait does not yet fall by half: by 15 to 31% at 2 GB, and by 24% at 4 GB.

What stops it differs with the cache size:

- At 2 GB, the SSD reads about 11 GB/s over the whole run, 84% of the day-one speed. A token takes as long as its reads: 0.66 GB at 11 GB/s is 60 ms. The guesses cut the misses by 56%, but the wrong ones add 42% of SSD bytes. Fewer bytes is the only lever here: fewer or better guesses, and a better cache policy.
- At 4 GB, the SSD reads only 61% of the day-one speed over the run. The 6 misses per token set the wait: each one starts only after its router, and takes about 1.2 ms. The spare bandwidth leaves room for more guesses, or for guesses with more lead time.

Other effects:

- The GPU is busy for less time per token: 28 ms instead of 34 at 2 GB. The idle gaps got shorter, so the GPU seems to keep a higher clock (ADR-024).
- The streaming gate stays bit-identical with prefetch. In the release build, the 2.15 GB cache had 860 misses in 64 tokens instead of 2,099. One slot per layer had 1,439 instead of 5,280.
- A new test on the synthetic model runs 2 guesses, 3 guesses and no prefetch. Each one must give the logits of all experts in RAM, bit for bit.
- The tuning step of milestone 6 sweeps the guess count, the guess depth and the cache policy with the simulator at 150 and 301 slots. Then it measures the best settings on the Mac, on the power adapter.
