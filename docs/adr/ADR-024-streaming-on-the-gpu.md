# ADR-024: Streaming on the GPU runner meets milestone 5

Date: 2026-11-21
Status: Accepted

## Context

Milestone 5 is the expert store and streaming on gpt-oss-20b, with a 2 to 4 GB cache budget. Its exit has two parts:

- The streaming test is bit-identical: a small cache gives the same logits as all experts in RAM.
- The reads reach 80% of the SSD speed that day one measured.

The expert store, its reader and its cache policy came before the kernels, and the CPU runner used them (ADR-006, ADR-012, ADR-013). If the cache cannot hold every expert, the GPU runner uses the store at each hand-off (ADR-021, ADR-023). It does not prefetch, so the decode waits for every miss.

ADR-001 takes 13 GB/s as the SSD speed of the M5 Pro: cold reads of one expert record with 8 reads in flight. 80% of it is 10.4 GB/s.

## Decision

1. `tests/model/gpu_streaming_test.cpp` is the streaming gate on the real weights. It decodes greedily with every expert in RAM, then reads the same tokens with a 2 GB cache and with one slot per layer. Every logit must be the same bits. A debug build checks 16 tokens, the release build 64.
2. `bench_decode` prints, for a run with misses: the misses, the SSD bytes and the expert wait per token, and the read speed during the waits. `--ssd` adds the share of a day-one speed. The read speed during the waits is the bytes divided by the wait, because the decode waits for every read.
3. The GPU runner reads experts with 8 threads and 1 MiB chunks. The reader's default, 4 threads with 4 MiB chunks, stays for the CPU runner: its prefetch settings come from runs with that reader (ADR-006).
4. `bench_decode` gets `--reader-threads` and `--chunk-mb`, and `GpuRunnerOptions` gets the reader setting, for later tuning.

## Alternatives Considered

- 8 threads with 4 MiB or 2 MiB chunks. They read no faster than the old setting.
- The same new setting for the CPU runner. Its prefetch reads one layer ahead and keeps other reads in flight, and on the M1 Pro its numbers came from 4 threads. A change there needs its own measurements.
- Prefetch on the GPU runner. It belongs to milestone 6, with the trace simulator.

## Consequences

The streaming gate in the release build, gpt-oss-20b on the M5 Pro, 64 tokens:

| Cache | Misses | Evictions | Logits |
| --- | --- | --- | --- |
| 2.15 GB | 2,099 | 1,937 | The same bits as with all experts in RAM |
| 0.32 GB, one slot per layer | 5,280 | 5,256 | The same bits |

`bench_decode`, 128 tokens, reads during the waits:

| Cache | Reader | Tokens/s | Misses per token | SSD per token | Read speed | Share of 13 GB/s |
| --- | --- | --- | --- | --- | --- | --- |
| 2 GB | 4 threads, 4 MiB | 12.7 to 13.1 | 35.1 | 0.465 GB | 11.08 to 11.18 GB/s | 85 to 86% |
| 2 GB | 8 threads, 1 MiB | 13.0 to 13.2 | 35.1 | 0.465 GB | 11.50 to 11.52 GB/s | 88 to 89% |
| 4 GB | 4 threads, 4 MiB | 25.8 to 28.5 | 12.9 | 0.171 GB | 9.32 to 10.43 GB/s | 72 to 80% |
| 4 GB | 8 threads, 1 MiB | 28.5 to 29.5 | 12.9 | 0.171 GB | 10.85 to 10.91 GB/s | 83 to 84% |

- Both parts of the milestone 5 exit hold for gpt-oss-20b on this Mac.
- With a 2 or 4 GB cache, the decode waits 16 to 40 ms per token for the SSD. The GPU work of a token takes about 15 ms. Streaming speed now depends on fewer misses and on reads that start earlier. That is the work of milestone 6: the cache policy and prefetch.
- With a small cache the GPU also runs slower: 29 ms of kernels per token with 2 GB, against 15 ms with all experts in RAM. The GPU idles long between segments, and it seems to lower its clock then. Prefetch, which shortens the idle gaps, can help there too.
