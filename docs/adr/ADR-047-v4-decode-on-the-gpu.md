# ADR-047: DeepSeek-V4-Flash decodes on the GPU with streamed experts

Date: 2026-11-22
Status: Accepted

## Context

Milestone 9 of the design doc runs DeepSeek-V4-Flash end to end on the GPU, with its experts streamed from the SSD. The exit: the teacher-forced gate passes, and the benchmark sits next to the performance model. The owner approved the plan and the Metal kernels on 2026-11-22. The CPU reference of milestone 8 (ADR-042 to ADR-046) is the check for the kernels.

## Decision

1. Three new kernel files hold 14 decode kernels for one token per pass:
   - `v4_linear.h`: the FP8 and FP4 round trips (`round_trip`) and the Hadamard transform. `fp8_matvec` multiplies by an FP8 matrix with 128 x 128 block scales, also for the grouped `wo_a`.
   - `v4_ops.h`: RoPE on neighbor pairs and its inverse, `hc_pre` with the Sinkhorn mix (also for the head), and `hc_post`. Also the router `v4_route`, by score or by token ID, and the clamped SwiGLU. `v4_expert_sum` adds the experts in the order of their IDs.
   - `v4_attention.h`: the compressor's state and its entries, the indexer's scores, the top-k choice and the attention.
   The existing `rms_norm`, `matvec_bf16` and `matvec_mxfp4` serve V4 too. `rms_norm` gets a flag for the per-head norm without a weight.
2. The activations stay in float32, as in the CPU reference. The round trips and the Hadamard transform give the CPU's bits, so the FP8 and FP4 roundings happen at the same places.
3. `top_k` is a radix select in one threadgroup: it finds the k-th largest score 8 bits at a time, then writes the chosen entries in index order. It handles any number of entries, and equal scores go to the lower index, as on the CPU.
4. `v4_attention` uses an online softmax that starts at the sink. It has no limit on the number of keys.
5. The runner (`model/deepseek_v4/gpu_runner.hpp`) reads the fixed weights of each layer from the repack's `fixed.safetensors` into a Metal buffer of their own: 7.79 GB in all. The embedding table stays in the file, and the CPU reads one row per token. A token runs as 44 command buffers. Between two of them, the CPU reads the router's choice and gets the experts' slots from the expert store. The store reads the misses from `experts.bin`.
6. The gate replaces the cloud fixtures of the design doc with the references on the Mac:
   - Each kernel against the CPU reference, on random data and on the small model's weights.
   - The small model: the GPU decode against the CPU model, token by token, and with a cache of 4 slots against every expert in RAM.
   - The exact check of each layer kind (ADR-044): the GPU's experts of layers 0, 2, 3 and 4 on the reference's own input.
   - The whole model: the 304 tokens of the ADR-045 fixture, decoded one by one, with the limits of ADR-045.
7. `bench_v4_decode` reads a prompt, generates greedily and prints the speed next to the performance model.

## Alternatives Considered

- Half-precision activations. One token per pass waits on memory, not on arithmetic, so half precision gains little and moves the roundings.
- The top-k on the CPU. That needs a second hand-off in each of the 21 CSA layers of a token.
- All scores of a head in threadgroup memory. That limits the keys to about 8,000, a context of about 1 million tokens in HCA layers.
- Fixtures from a cloud run of the whole model. The CPU reference and DeepSeek's code on the Mac give the same check without a cloud run.

## Consequences

Measured on 2026-11-22 on the M5 Pro with Xcode 27.3 beta 2, release build:

| Check | Result |
| --- | --- |
| Round trips and Hadamard against the CPU | the same bits, ties included |
| 9 errors put into the kernels on purpose | all 9 make a test fail |
| Small model, GPU against the CPU model, 36 tokens | logits within 3.2e-7, layer outputs within 1.1e-6 of their largest value |
| Small model, cache of 4 slots against all experts in RAM | the same bits |
| Real experts on the reference's input, layers 0, 2, 3, 4 | lowest cosine 1 - 1.6e-8 to 1 - 3.4e-7, largest row error 6.3e-5 to 2.5e-4 |
| Whole model, logits at positions 300 to 303 | cosine 1 - 8.3e-4, 1 - 2.4e-3, 1 - 5.0e-4, 1 - 7.0e-4 |

- At position 300 the GPU picks "." where the reference picks ",". The reference rates the two 0.019 apart, and the CPU port picks "." too (ADR-045). The other three top tokens are the reference's.
- On the experts' own input the GPU differs more than the CPU port (1 - 1e-14). It sums in another order, and an FP8 rounding of the activations can tip to the neighbor value. The limits are a cosine of 1 - 1e-6 and a row error of 1e-3. The routing weight after w2 gives 1 - 3.5e-4.

Decode speed with a prompt of 64 tokens and 64 tokens generated greedily:

| Expert cache | Share of the experts | Misses | SSD reads per token | Decode | Performance model | Measured / model |
| --- | --- | --- | --- | --- | --- | --- |
| 4 GB, 299 slots | 2.7% | 55.2% | 1.90 GB | 3.64 tokens/s | 5.66 tokens/s | 64% |
| 8 GB, 598 slots | 5.4% | 38.3% | 1.32 GB | 4.61 tokens/s | 7.47 tokens/s | 62% |

- The SSD reads at 12.7 to 12.9 GB/s during the waits. The design doc estimated about 2.5 tokens/s at 70% misses.
- With 8 GB, a token takes 217 ms: 104 ms waiting for experts, and 113 ms for the rest. The model expects 32 ms of RAM reads for the rest. The simple first kernels and the 44 hand-offs take the difference. They are the next levers, with prefetch and the hash layers, whose experts are known from the token ID.
- The process peaks at 12.0 GB with 4 GB of experts, and 16.0 GB with 8 GB.
- A prompt goes token by token: 64 tokens take 16 to 20 s. Prompt passes on TensorOps come later.
- The exit of milestone 9 holds: the teacher-forced gate passes, and the benchmark sits next to the performance model.
