# ADR-058: V4 decode attention computes each key's weight and row once per step

Date: 2026-11-23
Status: Accepted

## Context

After ADR-057, the GPU's work is about half of each decode token with the default cache bonus of `macinfer chat`. The owner asked for faster kernels. A profile with `bench_v4_decode --kernel-times --cache-bonus 0.32` and the coding prompt of ADR-057 showed 54.7 ms of GPU time per token. The large products already read memory at 245 to 292 GB/s, against Apple's figure of 307 GB/s. `v4_attention` took 3.51 ms per token, 82 µs per layer, for about 126 keys.

The kernel runs one threadgroup per query head. For each step of 64 keys, every one of its 256 threads computed all 64 weights. Inside the sum over the keys, each key's row came from `chosen`. That is a second device read, and the row's own read had to wait for it.

## Decision

1. In each step, the SIMD group that scores key j also keeps the key's row index in threadgroup memory. The top bit of the index marks a compressed entry (`kAttentionEntryBit`).
2. After the step's largest score is known, thread j computes the weight of key j once into threadgroup memory. The sum over the keys reads the weights and the row indexes from there.
3. The sum loads the values of 8 keys first (`kAttentionLoadsAhead`), then adds them in key order.
4. Every value and the order of every sum stay as before. So the kernel gives the same bits as before, and as the prompt pass's kernel in `v4_prompt.h`.

## Alternatives Considered

- Several heads per threadgroup, so that the heads share one read of each key. It is a larger rewrite for about 2 ms more per token at best.
- Half-precision keys or weights. The results then differ from the reference's float32.

## Consequences

Measured on the M5 Pro on 2026-11-23, with Xcode 27.3 beta 2 and the release build. Each run decodes 64 tokens of the coding answer with the automatic cache and a bonus of 0.32, with `--kernel-times`:

| | Before | Weights and rows once | And 8 loads ahead |
| --- | --- | --- | --- |
| `v4_attention`, per token | 3.51 ms | 3.06 ms | 2.95 ms |
| All kernels, per token | 54.7 ms | 53.9 ms | 53.9 ms |

- The timestamps of `--kernel-times` make each kernel wait for the one before it, so these times only compare kernels. The gain of about 0.6 ms per token is below the run-to-run noise of the decode speed.
- The 32 tests of the CPU attention, `V4Attention`, `V4Prompt` and `DeepseekV4Attention` pass. `V4Prompt` checks that a pass gives the same bits as this kernel.
- The timing model of ADR-057 gives about 3% more speed for 7 ms less GPU time per token. Much of the GPU's time already overlaps the SSD reads. More kernel work is worth more on a Mac with more RAM, where the SSD reads less.
