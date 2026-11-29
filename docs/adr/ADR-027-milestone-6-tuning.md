# ADR-027: Milestone 6 keeps the prefetch defaults, and the wait does not halve

Date: 2026-11-21
Status: Accepted

## Context

After ADR-026, the GPU runner prefetches 4 guesses per layer, one layer ahead. Milestone 6 asks for two things: a miss rate within 5 points of the trace simulator, and half the SSD wait per token. For gpt-oss-20b on the M5 Pro, the wait fell from 40.1 to 27.6 ms with a 2 GB cache. With 4 GB it fell from 15.7 to 11.8 ms.

## Decision

1. The prefetch defaults stay: 4 guesses per layer, one layer ahead, and a reader of 8 threads with 1 MiB chunks. The cache policy keeps its periods: scores halve every 8 tokens, and a quota moves every 64 tokens.
2. Milestone 6 closes with its first exit part met and its second part not met.

## Alternatives Considered

All runs used `bench_decode`, 128 tokens, with the Mac on battery power. The simulator replays used the four traces of ADR-012 and one `bench_decode` trace.

| Tried | Result |
| --- | --- |
| Halving every 4 to 32 tokens, quota moves every 0 to 128 tokens | Misses change by about 0.2 per token in the replay |
| 2 or 3 guesses at 2 GB | 2 guesses: 30.5 ms. 3 guesses: 27.3 ms, the same as 4 |
| 5 or 6 guesses at 4 GB | Fewer misses, but a longer wait: 12.7 and 14.3 ms |
| 2 or 4 more guesses two layers ahead | 11.66 and 11.94 ms at 4 GB: no gain |
| 12, 16 or 24 reader threads, 0.5 MiB chunks | Slower at both sizes |
| At most 2, 4 or 6 guess chunks in flight | No gain |
| A guess evicts only a low-score expert | The rule refuses most guesses, and the replay gives more misses at every setting |

## Consequences

- The miss rate holds. A replay of each run's own trace gives its miss rate within 0.1 points.
- The wait falls by about 31% at 2 GB and 25% at 4 GB, not by half.
  - At 2 GB the SSD is the limit: a token takes as long as its 0.66 GB of reads.
  - At 4 GB about 6 misses per token are left. They are experts that no guess covered. Each read starts after its router and takes about 1.2 ms.
- A larger cache is the strongest lever. For example, 6 GB gave a wait of 4.8 ms and 8 GB gave 2.7 ms. Cache-aware routing (design doc, speed roadmap) can raise the hit rate too, but it changes the output.
- The measurements ran on battery power. A clean rerun on the power adapter is still open.
