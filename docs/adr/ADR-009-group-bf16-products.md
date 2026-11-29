# ADR-009: Run a layer's BF16 products that read the same input in one parallel loop

Date: 2026-11-15
Status: Accepted

## Context

Per decode token, the CPU runner computed 144 BF16 matrix-vector products: per layer q, k, v, o, the router and the guess for the next layer, then the output head. Each product was one parallel loop over all cores, and each loop ends with a wait for its slowest core. The small products pay this cost most: k and v hold 2.9 MB each, the router and the guess 0.18 MB each.

A temporary timer in the runner measured the BF16 products at 28.2 to 29.3 ms per token. `bench_cpu_ops` measured one token's attention and router products (1.28 GB) at 15.8 to 16.3 ms, 79 to 81 GB/s. The output head alone reaches 118 GB/s, so the same bytes at that speed take about 10.8 ms.

In the decode plan, q, k and v are consecutive steps that read `normed`. A layer's router and the guess for the next layer are also consecutive and read `normed`.

## Decision

1. `matvec_bf16` gets a batch form, `matvec_bf16(span<const Bf16Product>, cols)`. It runs products with the same number of columns in one parallel loop. Their row counts can differ, and a range of rows can cross from one product into the next.
2. The CPU runner groups consecutive BF16 products (Linear, Router, RouterGuess) that read the same input. A product that writes the shared input ends the group, so no product reads what another one writes. The plan stays the same: the grouping is the CPU runner's own choice, and the GPU runner decides its own kernels.
3. After the batch, the runner does what each step needs in plan order: the router's top-k, then the guess's prefetch.
4. A loop splits its rows into ranges of 64, as before.

`bench_cpu_ops`, one token's attention and router products, 24 layers, 1.28 GB from RAM, best of 7:

| Version | ms per token | GB/s |
| --- | --- | --- |
| One call per product (before) | 15.8 to 16.3 | 79 to 81 |
| Grouped, ranges of 16 rows | 14.9 and 15.0 | 85 and 86 |
| Grouped, ranges of 32 rows | 14.3 and 14.5 | 89 and 90 |
| Grouped, ranges of 64 rows (chosen) | 13.5 to 14.3 | 90 to 95 |
| Grouped, ranges of 128 rows | 13.8 and 14.2 | 90 and 93 |

In the runner, the temporary timer measured the BF16 products at 26.3 to 27.2 ms per token, in 73 loops instead of 144.

Runs of `p32.txt` with 256 new tokens and a 4 GB expert cache, alternating with a build that had grouping switched off:

| Version | Decode tokens/s | Compute ms/token | Expert wait ms/token |
| --- | --- | --- | --- |
| Grouping off | 8.5 and 8.9 | 60.5 and 59.0 | 56.0 and 52.2 |
| Grouping on (now) | 9.2, 8.3 and 8.6 | 55.7, 58.6 and 56.2 | 52.4, 60.4 and 58.4 |

The greedy answer is the same in all runs, byte for byte.

## Alternatives Considered

- A grouped step in the decode plan. The GPU runner shares the plan, and on the GPU, joining q, k and v is a kernel decision. Grouping in the CPU runner keeps the plan as it is.
- One weight matrix for q, k and v, joined at load time. That needs a copy of 28 MB per layer or a repack change, for the same gain.
- A thread pool whose threads spin between loops. Most of the remaining gap to 118 GB/s is the start and the end of each loop, which a spinning pool shortens. It burns CPU while the runner waits for the SSD. Not tried, as in ADR-007.

## Consequences

- A token runs 73 BF16 loops instead of 144, and compute drops by about 2 to 3 ms per token.
- Decode speed does not change measurably, because the SSD is the limit (ADR-007, ADR-008). These runs were faster than earlier runs of the same code on the same day. Other load on the Mac changes from hour to hour, so only runs that alternate are comparable.
- The results stay the same bit for bit: each row runs the same dot product as before.
- Nothing in the grouping depends on the chip. Grand Central Dispatch spreads the ranges over the cores that the Mac has.
