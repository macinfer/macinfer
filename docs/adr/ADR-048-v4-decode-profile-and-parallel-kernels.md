# ADR-048: A profile of the V4 decode, and parallel hyper-connection mixes and router

Date: 2026-11-22
Status: Accepted

## Context

ADR-047 measured 217 ms per token for DeepSeek-V4-Flash with an 8 GB expert cache on the M5 Pro. Expert waits took 104 ms of it. The performance model expects 32 ms of RAM reads for the rest, but the rest took 113 ms. The runner did not show where that time went. On 2026-11-22 the owner asked for a profile, and then for a fix of the slow kernels that the profile found.

## Decision

1. The runner sums a profile of each token in `DecodeProfile`:
   - The wall time of `forward()`.
   - The GPU busy time of the token's command buffers, and the GPU idle time between them. Both come from the queue's timing log.
   - The time of the hand-offs on the CPU, and the expert waits inside them.
2. `CommandQueue::drain_timings_through(value)` waits until the timing log holds every submit up to `value`, with a time limit. Metal calls the feedback handler on its own thread a little after the timeline signals. Without the wait, the next token threw away the late timings. In a test of 8 tokens, 1 of 40 command buffers was missing.
3. With `GpuRunnerOptions::kernel_times`, the runner writes a GPU timestamp after each dispatch and sums the time per kernel label. Each timestamp makes the GPU finish a kernel before the next one starts. So the option finds slow kernels, but it does not measure speed. `bench_v4_decode` prints the profile, and with `--kernel-times` the time of each kernel.
4. The profile showed two slow kernels, `hc_pre` and `v4_route`. Each one ran a token on one threadgroup or on one thread:
   - `hc_pre` computed the 24 mixes of a token in one threadgroup. Each mix is a dot product of the 16,384 stream values with a row of `fn`. The new kernel `hc_mixes` runs one threadgroup per token and mix row, so the GPU reads the 1.5 MB of `fn` in parallel. `hc_pre` keeps the Sinkhorn step and the weighted sum of the streams.
   - The Sinkhorn step runs on one thread. Its loops went over a stream count from the parameters, so its arrays went to the thread's stack memory. The count is now fixed at 4, the `hc_mult` of V4-Flash. The compiler unrolls the loops and keeps the 4 x 4 matrix in registers.
   - `v4_route` ran one thread per token. Now a threadgroup per token gives one thread to each expert. Each of the k picks takes the largest score in each SIMD group, then compares the 8 SIMD groups. On a tie, the lower expert ID wins, as in the CPU's partial sort.
5. The runner refuses a config outside the limits of these kernels with `Unsupported`. The limits are 256 experts, 8 experts per token, exactly 4 streams, and a hidden size that is a multiple of 4.

## Alternatives Considered

- The Sinkhorn step on 16 threads, one per value of the matrix. With fixed loops, a whole `hc_pre` takes 8 µs on the M5 Pro. A parallel version also adds the sums in another order than the CPU.
- One kernel for the mixes and the rest of `hc_pre`. The rest needs all 24 mixes of a token, and a Metal dispatch has no barrier across threadgroups.
- A version of the Sinkhorn step for each stream count from 1 to 4. No model uses a count other than 4, and no test covers the other counts.

## Consequences

Measured on 2026-11-22 on the M5 Pro on battery, with Xcode 27.3 beta 2, release build. The prompt has 64 tokens, the run generates 64 tokens greedily, and the expert cache holds 8 GB:

| Per token | Before | After, run 1 | After, run 2 |
| --- | --- | --- | --- |
| Wall time | 235.5 ms | 173.5 ms | 187.6 ms |
| GPU busy | 99.2 ms | 52.2 ms | 61.1 ms |
| GPU idle between command buffers | 134.1 ms | 117.3 ms | 126.0 ms |
| Expert waits | 106.2 ms | 97.4 ms | 99.8 ms |
| Wall time outside the expert waits | 129.3 ms | 76.1 ms | 87.8 ms |
| Expert misses | 38.3% | 35.9% | 35.9% |
| Decode | 4.24 tokens/s | 5.76 tokens/s | 5.33 tokens/s |
| Share of the performance model | 57% | 74% | 68% |

GPU time per token with `--kernel-times`, a prompt of 32 tokens and 32 generated tokens. The middle column is the first fix, with the Sinkhorn arrays still on the stack:

| Kernel | Before | First fix | After |
| --- | --- | --- | --- |
| `hc_pre`, 87 per token | 38.13 ms | 8.76 ms | 0.71 ms |
| `hc_mixes`, 87 per token | none | 0.98 ms | 0.79 ms |
| `v4_route`, 43 per token | 8.88 ms | 0.55 ms | 0.40 ms |
| All kernels | 107.6 ms | 76.1 ms | 54.0 ms |

- The before and after runs have different misses, so the wall time outside the expert waits compares them best: 129 ms before, 76 to 88 ms after.
- The two runs after the fix have the same kernels and the same misses, but 9 ms of difference in GPU busy time. On battery, the GPU clock changes from run to run.
- The gate of ADR-047 still passes, inside the limits of ADR-045. At position 300, the whole-model logits have a cosine of 1 - 1.1e-3 to the reference. At positions 301 to 303, they have 1 - 8.3e-4, 1 - 4.0e-4 and 1 - 6.0e-4.
- The kernel test of `hc_post` now measures its error against the largest stream value of the token, because `hc_post` sums `comb` times the streams. One float step in `comb` moved a small output by more than 2e-6 of itself. The error is 5.8e-7, and the limit stays 2e-6.
- New tests: `DeepseekV4Gpu.ProfileCountsTheTokensAndKernels`, `DeepseekV4Gpu.RejectsAConfigPastTheKernelLimits` and `MetalQueue.DrainThroughAValueWaitsForItsTiming`. With the old drain, the last test fails in its first round.
- The next levers: the MXFP4 expert matvecs (14.8 ms) and the FP8 matvecs (about 22 ms) now lead the kernel table. Outside the expert waits, the GPU is idle 20 to 26 ms per token during the 43 hand-offs. Prefetch and the hash layers come after them.
