# ADR-034: The power adapter does not change the benchmark results of milestones 4 to 7

Date: 2026-11-21
Status: Accepted

## Context

The benchmarks of ADR-022 to ADR-032 ran on battery power, with other apps open. During some runs of ADR-022 a video played. The design doc's rules ask for the power adapter and no other apps. ADR-027 and ADR-032 left a clean rerun open.

ADR-022 also left a problem open. About half of the runs on the hand-off path were slow. In them, the GPU started each gated segment 114 to 218 µs late instead of about 9 µs. Decode then reached only 47 to 54 tokens/s instead of 64. The owner postponed six runs on the power adapter with no video, to find out whether battery power or the video caused it. Since then, with every expert in RAM, the resident fast path (ADR-023) runs a token as one command buffer. So in that case `bench_decode` no longer measured the gated segments.

## Decision

1. The numbers of ADR-023, ADR-026, ADR-027 and ADR-032 stand. On the power adapter the same benchmarks fall in the ranges that battery power gave.
2. `bench_decode` gets `--hand-offs`. With every expert in RAM, it keeps the hand-off at each router (`GpuRunnerOptions::resident = false`) and preloads every expert. Then a run measures the gated segments of ADR-021 with no SSD reads.
3. The benchmark rules of the design doc stay: power adapter, no other apps. The comparison with other engines uses them.
4. The slow gated starts stay an open item. Battery power and the video do not explain them.

## Alternatives Considered

- Correct the old ADRs. They record what their runs measured. This ADR gives the rerun next to them.
- Rerun on the adapter only the runs that failed an exit. The numbers that passed an exit can depend on the power source too, so all of them ran again.

## Consequences

Measured on 2026-11-21 on the M5 Pro, with gpt-oss-20b and Xcode 27.3 beta 2. The Mac ran on the power adapter in High Power mode, with no video and no other apps. The outputs are in `bench/results/adapter-reruns-apple-m5-pro-24gb-20261121/`, on the measuring Mac only: that folder is not in git.

| Benchmark | On battery | On the power adapter |
| --- | --- | --- |
| `bench_decode`, every expert in RAM, 6 runs | 65.3 to 66.8 tokens/s, 84 to 86% of the limit (ADR-023) | 64.7 to 66.1 tokens/s, 83 to 85% |
| `bench_decode --hand-offs`, every expert in RAM, 6 runs | 64 tokens/s in fast runs, 47 to 54 in about half of the runs (ADR-022) | 61.5 to 63.8 tokens/s in 5 runs, 53.6 in 1 run |
| 2 GB cache, no prefetch, 3 runs | 12.4 tokens/s, 40.1 ms of expert wait (ADR-026) | 12.9 to 13.2 tokens/s, 40.5 to 41.1 ms |
| 2 GB cache, 4 guesses, 3 runs | 14.9 to 16.6 tokens/s, 27.6 to 34.2 ms | 16.0 to 16.6 tokens/s, 28.4 to 32.5 ms |
| 4 GB cache, no prefetch, 3 runs | 28.4 to 29.2 tokens/s, 15.7 ms | 27.9 to 28.4 tokens/s, 15.8 to 16.1 ms |
| 4 GB cache, 4 guesses, 3 runs | 33.1 to 33.3 tokens/s, 11.8 to 12.0 ms | 32.0 to 32.2 tokens/s, 11.9 to 12.1 ms in 2 runs. 27.8 tokens/s, 15.7 ms in 1 run |
| `bench_prefill`, 2,048 tokens, every expert in RAM, MXFP4 and baseline | 2.78 s and 3.65 s (ADR-032) | 2.78 s and 3.73 s |
| `bench_prefill`, 2,048 tokens, 2 GB cache, MXFP4 and baseline | 5.48 s and 6.35 s | 5.48 s and 6.37 s |

- The exits of milestones 4 and 7 hold on the adapter. Milestone 6 stays as ADR-027 closed it: prefetch cuts the expert wait by 20 to 30% with 2 GB and by about 25% with 4 GB, not by half.
- In the slow run with `--hand-offs`, each segment waited 106 µs from its gate to its start. In the 5 fast runs it waited 13 to 15 µs. So the slow starts still occur on the adapter with no video, in 1 run of 6.
- One run with 4 GB and prefetch was as slow as a run with no prefetch. The other two runs of that setting matched battery power. The cause is not known.
- With every expert in RAM, the hand-off path decodes a little slower than in ADR-022 (61.5 to 63.8 against 64.0 to 64.4 tokens/s). Since ADR-026 that path prefetches, so it runs the early routers and the prefetcher at each hand-off.
- The resident fast path has no gates, so the slow starts do not affect it. Streaming keeps the gates, and its expert wait is much longer than a slow start.
