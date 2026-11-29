# ADR-028: TensorOps matmul2d runs the MXFP4 experts on the checkpoint's bytes

Date: 2026-11-21
Status: Accepted

## Context

Milestone 7 runs prefill on Metal 4 TensorOps (`mpp::tensor_ops::matmul2d`). Its exit is a prefill that is faster than a dequantize-to-fp16 baseline on a 2,048-token prompt. Milestone 1 asked first for a clear yes or no: does matmul2d take the official MXFP4 expert bytes? Until Xcode was installed, no kernel ran. The SDK of Xcode 27.3 beta 2 gives these facts:

- `MPPTensorOpsMatMul2d.h` pairs FP4 E2M1 only with half or with FP4. There is no pair of float and FP4.
- A tensor can carry a second plane of E8M0 scales, one per block of 32 values along its innermost dimension. If the right operand has scales, it must be transposed. MXFP4 weights store rows of K values, so they fit this rule.
- `MTLTensor.h` requires every stride after the first to be a multiple of 128 bytes for FP4 and E8M0 tensors. A gpt-oss-20b expert row has 1,440 bytes of codes and 90 bytes of scales, so `MTLTensor` objects cannot use the checkpoint's layout. The MSL headers set no such rule for a tensor that a kernel builds from a device pointer with explicit strides.

## Decision

1. `src/kernels/matmul.h` has three kernels for Y = X W^T, one for each input pair that the passes need: `matmul_f16` (half and half, the baseline), `matmul_bf16` (float and BF16) and `matmul_mxfp4` (half and MXFP4). Each threadgroup computes a tile of 64 tokens by 32 outputs with 4 SIMD groups. It sums into a cooperative tensor that starts at zero.
2. `matmul_mxfp4` builds its weight tensor inside the kernel, from the device pointers of the repack's code and scale parts, with the checkpoint's row stride. The repack does not change, and the engine makes no `MTLTensor` objects.
3. The expert inputs are half. The owner accepted this for prefill on 2026-11-21. The one-token path stays the bit-exact reference.
4. The attention projections get 16-bit inputs in the next step too. With float inputs, the BF16 kernel is three times slower.
5. The build keeps the Metal compiler's default language version. With Xcode 27.3 beta 2 that is MSL 4.1, which has multi-plane tensors.
6. `metal::dispatch()` takes a 2D grid and a span of arguments. `bench/gpu.hpp` holds the GPU setup that `bench_matvec` and the new `bench_matmul` share.

## Alternatives Considered

- A repack with rows padded to 128 bytes. Then `MTLTensor` objects can use the weights, but each expert record grows by about 9%, and decode streams those bytes from the SSD.
- Dequantize each expert to half before the matmul. That is the baseline of the milestone exit. It writes and reads four times the weight bytes.
- Float inputs to the projections. They need no rounding, but they run at about 7.8 TFLOP/s against 24.

## Consequences

The four new kernel tests pass. They cover half times half, float times BF16, and half times MXFP4 with rows of 2,880 values. The fourth test runs half times MXFP4 on the first 256 rows of a real gpt-oss-20b expert. Each output is within the float summing tolerance of the CPU reference. So the answer to milestone 1 is yes.

`bench_matmul` on the M5 Pro, Xcode 27.3 beta 2, on battery power, best of 5 runs, ms per matmul:

| Tokens | Expert gate_up MXFP4 | Expert gate_up half | Expert down MXFP4 | Expert down half | q_proj, float inputs |
| --- | --- | --- | --- | --- | --- |
| 64 | 0.110 | 0.190 | 0.061 | 0.093 | 0.225 |
| 128 | 0.186 | 0.242 | 0.109 | 0.096 | 0.402 |
| 512 | 0.714 | 0.706 | 0.361 | 0.358 | 1.557 |
| 2,048 | 3.108 | 2.834 | 1.541 | 1.389 | 6.099 |

- In a pass of 512 tokens, an expert of gpt-oss-20b sees about 64 tokens on average (4 of 32 experts per token). There MXFP4 is 1.5 to 1.7 times faster than half weights, before the baseline pays for its dequantize step. From about 512 tokens per matmul, both reach about 24 TFLOP/s, and half weights are up to 10% faster.
- With half or BF16 inputs, q_proj at 512 tokens takes 0.50 ms instead of 1.56 ms.
- Nothing here ran on an M1-class GPU, because the M1 Pro is no longer available. The prefill path must check for Metal 4 tensor support at run time and keep the one-token path (ADR-010).
- The 64 x 32 tile is Apple's example. Tile shapes and the tile order are open for tuning.
