# ADR-022: The MXFP4 kernel decodes FP4 codes without a table

Date: 2026-11-21
Status: Accepted

## Context

After ADR-021, the GPU runner decoded gpt-oss-20b at 56.5 to 57.6 tokens/s on the M5 Pro, and the kernels set the speed. The GPU timestamps of `bench_decode --kernels` split each token's 17 ms of GPU time. The MXFP4 expert products ran at 189 to 195 GB/s, 66 to 68% of the measured limit of 287.8 GB/s. In the same runs, the BF16 projections reached 92% and the output head 100%. That cost about 2.2 ms per token.

`bench_matvec` at first showed the MXFP4 kernel at 80 to 84%. Its weights held a repeating pattern of a few codes. With random codes, as in real weights, it also fell to 66 to 68%. The kernel looked up each 4-bit E2M1 code in a 16-entry table in constant memory. The constant cache serves one address at a time. If the 32 lanes of a SIMD group read different entries, their reads queue up. The kernel also read each 16-byte block one byte at a time.

## Decision

1. The kernel decodes the codes with bit operations. An E2M1 code has a sign bit, two exponent bits with bias 1 and one mantissa bit. Put at bits 15 and 11 to 9 of a half, it gives the code's value times 2^-14. That holds for the subnormal code 0.5 too, because a half has subnormals of its own.
2. Four codes decode at once, as a `ushort4` to a `half4` to a `float4`.
3. Each lane loads a 32-value block as one 16-byte `uint4`. It reads the block's 32 inputs as eight `float4` values, split into even and odd positions to match the nibbles.
4. The block sum is multiplied by 2^14 and by the block's E8M0 scale once. A power of two changes no digit of the sum.

## Alternatives Considered

- The table in threadgroup memory. Threadgroup memory serves different addresses in parallel, but each threadgroup must fill the table first, and a barrier follows.
- A table in registers, indexed with a select chain. It costs more instructions per code than the bit operations.
- Leave the kernel and fuse steps first. The small steps cost 1.6 ms per token, less than the 2.2 ms that the experts lost.

## Consequences

`bench_matvec` with random codes, and `bench_decode`, on the M5 Pro with gpt-oss-20b:

| Measurement | Before | After |
| --- | --- | --- |
| gate_up, 4 x 5760 x 2880 | 196 GB/s, 68% | 282 GB/s, 98% |
| down, 4 x 2880 x 2880 | 189 GB/s, 66% | 269 GB/s, 94% |
| Kernels while the GPU is busy | 223 GB/s, 77% | 247 to 252 GB/s, 86 to 88% |
| Decode, all experts in RAM | 56.5 to 57.6 tokens/s | 64.0 to 64.4 tokens/s, 83%, in a fast run |

- The kernel tests, the whole-model gate (worst cosine 0.999999999902) and the greedy answer of `p32.txt` give the same results as before.
- About half of the decode runs are slow: the GPU starts a gated segment 114 to 218 µs after the CPU opens the gate, instead of about 9 µs. Those runs reach only 47 to 54 tokens/s. A higher QoS class for the polling thread does not change it. The next step must make decode independent of that start. One way is the hit-only fast path: if every expert is in RAM, it needs no hand-off.
- A benchmark must use data like the real one: a kernel's speed can depend on the values it reads.
