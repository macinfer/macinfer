# ADR-006: Prefetch reads wait for demand reads, and guess one token's experts

Date: 2026-11-15
Status: Accepted

## Context

In the design document, the prefetch runs the router of layer L + 1 on the hidden state of layer L. Then it reads the top 8 guesses that miss the cache. The document assumes that a wrong guess costs only SSD bandwidth.

The first CPU runs (ADR-005) showed the opposite: decode was slower with prefetch than without. The runs used the M1 Pro and the real gpt-oss-20b weights, with a 4 GB expert cache (39% of the experts). The prompt was `p32.txt`, with 256 new tokens. The counters at the end of the run showed the cause:

| | Prefetch reads | Used | Read from the SSD | Decode |
| --- | --- | --- | --- | --- |
| No prefetch | 0 | | 120 GB | 6.5 tokens/s |
| 8 guesses, one read queue | 27,226 | 37% | 418 GB | 4.7 tokens/s |

The guesses read 3.5 times the bytes of no prefetch, about 1.2 GB per token. The run moved about 6 GB/s on average. That is more than the 4.4 GB/s of `bench_ssd_read`, so part of it probably came from the macOS file cache. The guesses kept the reader busy, and the reads that a step needed waited behind them in the reader's one queue.

## Decision

1. The reader has two queues (`ReadPriority`). If a demand chunk waits, a free thread takes it. A thread takes a prefetch chunk only if no demand chunk waits.
2. When a step needs an expert whose prefetch is still queued, `ExpertStore::acquire()` moves that read to the demand queue (`Reader::promote()`).
3. The CPU runner guesses as many experts per layer as one token uses: 4 for gpt-oss-20b. `--prefetch-guesses` overrides it.

Measured with the same setup, two runs each where shown:

| Prefetch | Decode tokens/s | Expert wait ms/token | Read from the SSD |
| --- | --- | --- | --- |
| None | 6.5 | 70 | 120 GB |
| 8 guesses, one queue (before) | 4.7 | 127 | 418 GB |
| 8 guesses, two queues | 4.7 and 5.1 | 110 | 418 GB |
| 4 guesses, one queue | 7.0 and 6.9 | | |
| 4 guesses, two queues (now) | 7.6, 7.9 and 8.1 | 44 | 169 GB |
| 2 guesses, two queues | 7.4 | | 131 GB |

The number of guesses matters most. The two queues add about 11% at 4 guesses.

## Alternatives Considered

- Turn prefetch off. Simple, but it gives up 19% of decode speed.
- Cancel the queued guesses of a layer once its real choice is known. This saves bandwidth for guesses that have not started. ADR-008 builds it later: it saves only 2% of the bytes, because most guesses start reading before the real choice is known.
- Guess only experts with a high router score. This needs a threshold per model, measured on traces.

## Consequences

- With prefetch, a token's experts are 4 extra lookups per layer, and about 20% of the prefetch reads are still wasted.
- The best number of guesses depends on the SSD speed and the cache size. The M5 Pro has a faster SSD, so it must be measured again there, with `--prefetch-guesses`.
- The design document's "top 8 guesses" is replaced by "one token's experts" until a measurement says otherwise.
