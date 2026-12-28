# ADR-106: Metal 4 matmul2d prompt passes for Gemma 4 and GLM-5.3-Flash

Date: 2026-12-28
Status: Accepted

## Context

In `v0.12.0`, `gpt-oss`, `DeepSeek-V4`, `Inkling-2-Mini`, `Qwen 4`, and `Mistral 5` ran prompt prefill linear projections on Apple GPU matrix units through `mpp::tensor_ops::matmul2d`. Two model families remained on scalar SIMD-group loops during prompt prefill:

1. Gemma 4 (`src/kernels/gemma4_ops.h` and `src/model/gemma4/gpu_runner.cpp`) ran `gemma4_matmul_bf16` (4 tokens per SIMD group) for attention projections, dense MLPs, routers, and routed experts. `run_prompt_chunk` also sorted active prompt experts by expert ID instead of ascending token frequency, which could evict high-frequency prompt experts before the end of a layer.
2. GLM-5.3-Flash (`src/kernels/glm5_next_ops.h` and `src/model/glm5_next/gpu_runner.cpp`) ran dense MLPs, shared experts, and routers inside a per-token loop during `run_pass`, and ran grouped routed FP8 experts through per-row scalar matvecs (`glm5_next_expert_gate_up_pass` and `glm5_next_expert_down_pass`).

## Decision

1. Add `src/kernels/gemma4_matmul.h` with `gemma4_matmul2d_bf16_f32` using `mpp::tensor_ops::matmul2d` (`32 x 128` tiles, 4 SIMD groups, float32 inputs, bfloat16 weights, float32 outputs). Dispatch it from `GpuRunner::encode_linear` whenever `tokens >= 8`, keeping `gemma4_matvec_bf16` for 1 token and `gemma4_matmul_bf16` for 2 to 7 tokens.
2. Sort active prompt experts in `gemma4::GpuRunner::run_prompt_chunk` by ascending prompt token count (tie-breaking by expert ID). This keeps the layer's hottest prompt experts resident at the end of the layer while keeping `scatter_weighted_add` summation deterministic across cache sizes.
3. Add `src/kernels/glm5_next_matmul.h` with `glm5_next_matmul_bf16_f32`, `glm5_next_matmul_fp8_f32` (32x128 tiles with 32-column threadgroup decode steps and 128x128 blockwise float32 scales), `glm5_next_clamped_swiglu_pass`, and `glm5_next_gather_rows_pass`.
4. Move GLM-5.3-Flash dense MLP, shared expert, and router projections out of the per-token loop in `run_pass` into batched `matmul2d` dispatches when `T >= 8` and column counts are multiples of 32. Run grouped routed FP8 experts through `glm5_next_gather_rows_pass`, `glm5_next_matmul_fp8_f32`, and `glm5_next_clamped_swiglu_pass` when `chunk_rows >= 8` and `hidden` and `inter` are multiples of 32, keeping the scalar pass kernels as fallback for smaller chunks or synthetic fixtures.

## Alternatives Considered

1. Converting prompt activations to `half` in Gemma 4 and GLM-5.3-Flash was deferred because both runners already keep float32 activations in their prompt buffers and `matmul2d` with `float` inputs matches single-token decode within `7e-4` on Gemma 4 and `2e-4` on GLM-5.3-Flash without extra conversion buffers or precision loss.
2. Using `matmul2d` for experts with 1 to 7 tokens was rejected because padding a 32-token tile for a 2-token expert wastes matrix-unit cycles compared to the existing narrow matvec kernels.

## Consequences

1. Every model family in MacInfer now executes prompt prefill projections on Apple GPU matrix units through `mpp::tensor_ops::matmul2d`.
2. Both Gemma 4 and GLM-5.3-Flash keep their existing scalar kernels as fallbacks for tiny chunks and unaligned test fixtures.
3. All `Gemma4Gpu.*`, `Glm5NextGpu.*`, and full `ctest --preset debug` tests pass with ASan, UBSan, and `-Werror`. Local checkpoints for Gemma 4 26B-A4B and GLM-5.3-Flash were not present on this machine, so end-to-end release `macinfer bench` numbers for those two checkpoints remain to be measured on a host that has them downloaded.
