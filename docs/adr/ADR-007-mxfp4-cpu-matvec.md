# ADR-007: Decode MXFP4 on the CPU with byte tables, and one parallel loop per layer

Date: 2026-11-15
Status: Accepted

## Context

After ADR-006, the CPU runner spent 79 ms of compute and 44 ms of expert wait per decode token on the M1 Pro. The MXFP4 matrix-vector product reached 32 GB/s, against 116 GB/s for BF16. MXFP4 holds each weight as a 4-bit E2M1 code, so the CPU must turn every code into a float32 before it multiplies.

The old kernel did this with NEON, the 128-bit SIMD instructions of Apple's CPU cores. It looked up each code in a table of int8 values, widened them twice to int32 and converted them to float32. That cost 3.5 instructions for every 4 weights, next to the 1 FMA (fused multiply-add) that does the real work. One core decoded a block of 32 weights in 3.1 to 3.8 ns.

The runner also called the product once per expert, 8 times per layer. Each call is one parallel loop over all cores, and each loop ends with a wait for its slowest core.

## Decision

1. The kernel decodes through two byte tables. An E2M1 value has at most two significant bits, so bytes 0 and 1 of its float32 are zero. One TBL instruction (a table lookup of 16 bytes at once) gives byte 2 for 16 codes, and one more gives byte 3. A two-register TBL then puts both bytes into four float32 lanes. That is 1.5 instructions for 4 weights.
2. The low nibbles of a block hold its even values and the high nibbles its odd values. The kernel decodes them in that order, so `matvec_mxfp4` reorders x the same way once per product, and all rows share it.
3. The kernel works on two rows at once, so they share each load of x. Each block sums into its own accumulators. One FMA then multiplies the block sum by the block's scale and adds it to the row total.
4. A batch form, `matvec_mxfp4(span<const Mxfp4Product>, rows, cols)`, runs several products of the same shape in one parallel loop. The CPU runner passes a layer's 4 experts together: 2 loops per layer instead of 8. A loop splits its rows into ranges of 64.
5. The tables come from the core decoders `fp4_e2m1_to_float` and `e8m0_to_float`, so the E8M0 NaN scale (0xFF) now gives NaN, as the decoder does. The old kernel gave 2^127.

One P core, the kernel variants on 64 hot rows of 2,880 values, best of 7:

| Kernel | ns per block of 32 | GB/s per core |
| --- | --- | --- |
| Old: int8 table, widen, convert, then zip back to order | 3.1 to 3.8 | 4.5 to 5.4 |
| int8 table on reordered x, no zips | 3.2 | 5.3 |
| Byte tables, then zip and shift to float32 | 2.7 | 6.4 |
| Byte tables, then two-register TBL (one row) | 2.3 | 7.3 |
| The same with one accumulator per block | 2.4 | 7.1 |
| Byte tables, then two-register TBL, two rows (chosen) | 1.94 | 8.8 |
| The same, four rows | 1.93 | 8.8 |

`bench_cpu_ops`, one token's expert math: 24 layers of 4 experts, 1.27 GB of weights from RAM, best of 5 or 7:

| Version | ms per token | GB/s |
| --- | --- | --- |
| Old kernel, one call per expert (before) | 55.3 and 61.5 | 20.7 to 23.0 |
| New kernel, one call per expert | 33.7 to 40.1 | 31.7 to 37.8 |
| New kernel, one call per layer, ranges of 16 rows | 26.9 and 28.2 | 45.0 to 47.3 |
| New kernel, one call per layer, ranges of 32 rows | 24.7 to 26.5 | 47.9 to 51.5 |
| New kernel, one call per layer, ranges of 64 rows (chosen) | 23.7 to 27.8 | 45.7 to 53.7 |
| New kernel, one call per layer, ranges of 128 rows | 23.3 and 24.6 | 51.6 and 54.5 |

Ranges of 64 and 128 rows were equal within the noise of this Mac. 64 rows keep more ranges for the slow efficiency cores to share.

A temporary timer around each product in the real runner measured the expert products. They took 48 to 49 ms per token with the old kernel and 25.5 to 25.9 ms with the new one. The runs used `p32.txt` and 128 new tokens, which is 226 one-token steps.

## Alternatives Considered

- FP16 or int8 activations. NEON then multiplies 8 or 16 values per instruction instead of 4, as llama.cpp does with int8. It is faster, but it rounds the activations, and the design keeps them in float32. Only the owner can change that.
- The variants in the table above. Each one was slower than the chosen kernel.
- A thread pool whose threads spin between products, instead of Grand Central Dispatch. It cuts the time to wake the threads, but it burns CPU while the runner waits for the SSD. Not tried.

## Consequences

- One token's expert math is 1.9 times faster in the runner, from 48 to 26 ms.
- Decode did not get faster. `p32.txt` with 256 new tokens and a 4 GB expert cache gave 7.7 and 7.8 tokens/s, against 7.6 to 8.1 before. Compute dropped to 72 to 74 ms per token, and the expert wait rose to 55 to 56 ms. A run of 128 new tokens gave 7.9 tokens/s, with 59 ms of compute and 67 ms of wait.
- The reason: the SSD is now the limit. A run reads 168.5 GB, about 0.48 GB per token. `bench_ssd_read` measured 4.2 to 4.4 GB/s with 4 reads in flight. At that speed, 0.48 GB takes at least 110 ms, and a token takes 128 ms. ADR-012 corrects this: cold, `experts.bin` reads 6.1 GB/s, so the reads take about 78 ms. The rest of the wait comes from reads that cannot start until the router of their layer has run. Faster compute only moves time from compute to wait.
- So the next gains on this Mac come from fewer SSD bytes per token. 2,004 of the run's 9,402 guessed reads were never used: 26.6 GB, 16% of the bytes. Cancelling stale guesses saved only 2% (ADR-008). A larger cache on the 24 GB Mac attacks that.
- In the 256-token runs, compute per group of 32 tokens moved between 62 and 92 ms. Before, it was a steady 77 to 82 ms. The cause is not known. The 128-token run stayed at 58 to 60 ms.
- The BF16 products now cost more than the expert products: 28 to 29 ms per token, in 144 calls. At 116 GB/s their 2.43 GB take 21 ms, so about 7 ms goes to small products such as k and v. The same batch idea applies to them.
- The results change only by float32 rounding, because the sums run in another order. The greedy answer of the 256-token run stayed the same, byte for byte.
- New tests check every code exactly, at even and odd positions. They also check the NaN scale, and that a batch equals one call per product, bit for bit.
