# ADR-043: The first parts of the DeepSeek-V4 CPU reference match DeepSeek's code

Date: 2026-11-22
Status: Accepted

## Context

Milestone 8 builds a CPU reference of DeepSeek-V4-Flash and checks each part against DeepSeek's own reference code (ADR-042). This ADR records the first parts and the decisions that came up while they were ported. On 2026-11-22 the owner asked for code first and ADRs after it.

## Decision

1. `tools/fixtures/make_deepseek_v4_fixtures.py` imports `inference/model.py` of the `0731` checkpoint. Before the import, it puts CPU versions of the six tilelang kernels into `sys.modules`. It also replaces the CUDA-only Hadamard transform with a matrix product. It runs in float32 with the quantization of a released checkpoint: FP8 weights, E8M0 scales and power-of-two activation scales. Its output files go to `tests/fixtures/deepseek_v4/`, 0.9 MB in all.
2. The CPU reference in `src/model/deepseek_v4/` has these parts now:
   - `config`: the configuration and the layer kinds.
   - `quant`: the FP8 and FP4 round trips and the Hadamard transform.
   - `rope`: the two RoPE tables.
   - `hyper_connections`: hc_pre, hc_post and hc_head with the Sinkhorn mix.
   - `linear`: the FP8 and FP4 linear layers.
   - `attention`: the attention of the window layers, with the sink and the grouped output.
3. The linear layers decode 128 weight rows at a time into float32 and multiply them with Accelerate's `cblas_sgemm`. Every V4 scale is a power of two. The reference sums the products of FP8 or FP4 codes per tile and then scales each sum. That result equals a float32 product of the decoded values, except for the order of the sums.
4. The fixtures use float32 activations. The reference runs with BF16 activations in production. The port copies the FP8 and FP4 steps, which the model was trained with, but not the BF16 rounding between the steps.
5. The RMS norms sum their squares in double. A norm feeds an FP8 rounding, and the double sum is the closest common value to the float32 sums of every order.
6. The RoPE port computes the cos and sin of a position at each use. The reference keeps a table of one row per position, which for the full context is 1,048,576 rows per table.

## Alternatives Considered

- NEON loops like the CPU runner of gpt-oss-20b. They give the same bits for a pass of n tokens and for n passes of one token (ADR-016). The V4 reference is the check for the GPU kernels, not a fast path, and sgemm needs much less code.
- BF16 activations in the fixtures, as in production. Then the port must copy each BF16 rounding of the reference to match it. The GPU kernels round in other places.
- Fixtures from mini-infer's port. ADR-042 rejected it, because it differs from DeepSeek's code in three places.

## Consequences

Measured on 2026-11-22 on the M5 Pro with Xcode 27.3 beta 2, torch 2.15.0 for the fixtures:

| Part | Fixture | Difference from the reference |
| --- | --- | --- |
| FP8 round trip, blocks of 128 and 64 | 13 rows of 512 values, amax from 2^-30 to 2^20, a zero row, ties | none, bit for bit |
| FP4 round trip | the same rows, with the 7 E2M1 ties | none, bit for bit |
| Hadamard transform | 4 rows of 128 | at most 2e-6 |
| RoPE cos and sin, both tables | 12 positions from 0 to 70,000 | at most 1e-5 |
| RoPE rotation and its inverse | 2 heads at 3 positions | at most 1e-6 |
| hc_pre, hc_post, hc_head | 5 tokens, 4 streams of 256 | at most 2e-6 |
| FP8 and FP4 linear | 5 tokens of 512, 384 and 256 outputs | at most 1e-6 |
| Window attention | a 20-token prompt pass, then 3 decode steps, window 8 | about 1e-7 |

The differences are relative to 1 + |reference value|.

- Without the FP8 rounding of the input, the FP8 linear moves by more than 1e-4. So the tests notice a port that skips it.
- With the indices of the hc_post mix swapped on purpose, the hc test fails at a difference of 3.1.
- After 20 Sinkhorn steps the columns of the mix sum to 1. On the random weights of the fixture, a row sum is still up to 0.3% away from 1.
- In the window attention test, every FP8 rounding on the way gives the reference's value. The limit of 1e-5 leaves room for other sgemm sum orders, not for an FP8 rounding that lands on the other side.
- `macinfer_engine` links the Accelerate framework. It is part of macOS on every supported Mac.
- A pass of n tokens and n passes of one token can differ in the last bits on the V4 CPU reference.
- Next: the compressor, the Lightning Indexer, CSA and HCA attention, the routing and the experts. After the download of the weights ends, the real-layer fixtures follow.
