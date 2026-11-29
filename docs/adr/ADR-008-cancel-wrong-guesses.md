# ADR-008: Cancel guessed reads that the layer's real choice proves wrong

Date: 2026-11-15
Status: Accepted

## Context

After ADR-007, decode on the M1 Pro with a 4 GB expert cache is limited by the SSD. A run of `p32.txt` with 256 new tokens reads 168.7 GB. Of its 9,400 guessed reads, about 2,000 were never used before their slots were taken again: 26.5 GB, 16% of the bytes.

The CPU runner guesses the experts of layer L + 1 while it computes layer L (ADR-006). The real choice of layer L + 1 comes one step later, from that layer's router. Then the guesses that the router did not pick are wrong for this token. Some of their reads still wait in the reader's prefetch queue. Those reads only take SSD time from reads that a step needs.

## Decision

1. If none of the chunks of a prefetch request is running, `Reader::cancel(id)` drops the request. Every chunk that has not finished must still wait in the prefetch queue, so no thread writes into the target. The request's callback then never runs, and the caller can reuse the target at once. A demand read, a promoted read and a running read are never cancelled.
2. If the read of a guess that this step did not take has not started, `ExpertStore::acquire()` cancels it. It does this after it marks the hits and before it places the misses, so the misses can take the freed slots.
3. The counters line of `macinfer generate` shows the cancelled guesses: `StoreStats::prefetch_cancelled` and `ReaderStats::cancelled`.
4. The runner keeps 4 guesses per layer.

Measured on the M1 Pro, `p32.txt`, 256 new tokens, greedy, 4 GB expert cache. The runs before and after alternated, with the binary of the commit before this one:

| Version | Prefill tokens/s | Decode tokens/s | Compute ms/token | Expert wait ms/token | Cancelled | Evicted unused | Misses | Read from the SSD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 guesses, no cancelling (before) | 7.9 and 8.6 | 8.2 and 7.5 | 68 and 73 | 53 and 59 | 0 | 2,002 and 2,005 | 3,319 and 3,328 | 168.7 GB |
| 4 guesses, cancelling (now) | 7.4 to 9.2 | 7.8 to 8.3 | 68 to 74 | 52 to 55 | 399 to 447 | 1,638 to 1,686 | 3,342 to 3,353 | 164.7 to 165.1 GB |
| 3 guesses, cancelling | 8.8 and 9.4 | 8.1 and 8.1 | 66 | 55 and 56 | 55 and 61 | 628 | 4,576 | 143.0 GB |

The greedy answer is the same, byte for byte, with and without cancelling.

## Alternatives Considered

- No cancelling. It is simpler, but each run reads 2% more bytes for nothing.
- Cancel the chunks of a running guess that have not started. The reader has 4 threads and 4 MB chunks, so the 4 chunks of an expert usually start together, and little is left to cancel. The slot also must wait until the running chunks end. Not built.
- 3 guesses per layer. They read 13% fewer bytes, but give 37% more misses, and decode speed is the same. `--prefetch-guesses 3` selects it.

## Consequences

- Cancelling catches only about 1 in 5 wrong guesses, and saves 2% of the SSD bytes. Decode speed does not change measurably.
- The reason: per token, only about 27 guesses miss the cache and need a read, about 1 per layer. The queue is short, so most guesses start reading within a few milliseconds, before the next layer's router knows the real choice.
- On the M5 Pro, the GPU computes a layer much faster, so less time passes between a guess and the real choice. More guesses can still wait in the queue then. The counters line shows how many get cancelled there.
- Neither fewer guesses nor cancelling changes decode on this Mac, which stays near 8 tokens/s. A larger expert cache, as on the 24 GB Mac, is the clearest way to fewer reads.
- Cancelling adds one pass over the layer's experts to each `acquire()`: 32 lookups for gpt-oss-20b.
