# ADR-029: The prefill matmuls take half inputs and add the bias in the tile

Date: 2026-11-21
Status: Accepted

## Context

ADR-028 showed that `matmul2d` multiplies half inputs with the checkpoint's MXFP4 experts. The BF16 kernel of the attention projections took float inputs, and it ran three times slower than with 16-bit inputs. The engine keeps its activations in float32. Every gpt-oss-20b projection and expert also has a BF16 bias. The exit of milestone 7 compares the prefill with a dequantize-to-fp16 baseline, which needed a kernel of its own.

On 2026-11-21 the owner accepted half inputs for prefill. The one-token path stays the bit-exact reference.

## Decision

1. All prefill matmuls take half inputs. A new kernel, `to_half`, rounds float32 activations to the nearest half, with ties to even. A value past the half range becomes infinity. `matmul_bf16` now takes half inputs with BF16 weights.
2. Half, not BF16, is the input type. Both run at the same speed, and half keeps 3 more bits of each value. For gpt-oss-20b the inputs stay far below the half limit of 65,504. SwiGLU clamps its output to at most 56 in size. Attention averages the value rows. An RMS norm output stays below 54 times its weight. The prefill gate of the next steps checks this on the real weights.
3. Each kernel adds the BF16 bias to its tile in registers before the store. The bias needs no extra pass.
4. The baseline of the milestone exit is `dequantize_mxfp4`, which writes each expert as half weights, followed by `matmul_f16`.

## Alternatives Considered

- BF16 inputs for the projections. They round the inputs as transformers does, but they keep fewer bits than half.
- A separate kernel that adds the bias after the matmul. It reads and writes Y once more.
- Write half activations directly from the norm, attention and SwiGLU kernels. That saves the `to_half` pass, a fusion for later steps.

## Consequences

The kernel tests pass. They cover the three matmuls with and without a bias, and `to_half` at the edges of the half range. `dequantize_mxfp4` gives exact values for every value that half holds. Another test shows that the baseline gives the MXFP4 result within the summing tolerance.

`bench_matmul` on the M5 Pro, Xcode 27.3 beta 2, on battery power, ms per matmul:

| Tokens | Expert gate_up, MXFP4 | Expert gate_up, baseline | Expert down, MXFP4 | Expert down, baseline | q_proj, half inputs |
| --- | --- | --- | --- | --- | --- |
| 64 | 0.129 | 0.302 | 0.070 | 0.089 | 0.137 |
| 128 | 0.191 | 0.385 | 0.112 | 0.134 | 0.173 |
| 512 | 0.732 | 0.852 | 0.371 | 0.404 | 0.518 |

- MXFP4 is faster than the baseline at every size. In a prefill pass of 512 tokens, an expert of gpt-oss-20b sees 64 to 128 tokens. There the gate_up product is 2.0 to 2.3 times faster.
- q_proj with half inputs takes 0.518 ms at 512 tokens, against 1.557 ms with float inputs in ADR-028.
- In the benchmark, the baseline writes all copies into one half matrix, so its matmul can read that matrix from the GPU's caches. A real prefill does the same: it dequantizes an expert and uses it at once.
- The prefill passes still cost one `to_half` pass for each matmul input.
