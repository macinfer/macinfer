# ADR-066: Inkling-2-Mini decodes NVFP4 in its own kernels and checks against transformers

Date: 2026-11-25
Status: Accepted

## Context

Milestone 10 ports Inkling-2-Mini from Thinking Machines (ADR-037). ADR-037 asks for one check before the milestone starts: what Metal's `matmul2d` accepts for the NVFP4 scales. On 2026-11-25 the owner approved the download of the release, `thinkingmachines/Inkling-2-Mini` at revision `c9d028302cd0`, 20.19 GB.

The release has these files and formats:

| File | Size | Content |
| --- | --- | --- |
| `model-00001-of-00001.safetensors` | 19.53 GB | The text model and a vision tower of 0.64 GB |
| `mtp.safetensors` | 0.64 GB | A drafter of the DSpark kind: 3 dense layers, blocks of 8 tokens and a Markov head |
| `tokenizer.json`, `tiktoken/tokenizer.model` | 29.6 MB | A BPE tokenizer with 200,058 tokens |

| Weights | Format |
| --- | --- |
| Experts of layers 0 to 19 | NVFP4: two FP4 E2M1 codes per byte, low nibble first. One E4M3 scale per 16 values of a row. One float32 factor per expert, `amax[e] / outer_scale_denominator` |
| Experts of layers 20 to 23 | MXFP8: E4M3 values with one E8M0 scale per 32 values of a row |
| Everything else | BF16, and float32 for the routing bias and the queries of the block residuals |

An NVFP4 expert takes 4,478,976 bytes and an MXFP8 expert 8,211,456 bytes. The 3,072 experts take 15.67 GB. The other text weights take 3.22 GB, and the embedding and the output head take 0.93 GB each of that.

The configuration agrees with the facts of ADR-037: 24 layers, 128 experts with 8 per token, and layers 6 to 17 run three times. The model also has parts that no earlier target has:

- No RoPE. A learned bias for each distance over the last 1,024 tokens gives the position, and 4-token causal convolutions run on the keys and the values.
- 20 layers attend to a window of 1,024 tokens. Layers 5, 11, 17 and 23 attend to all tokens.
- The queries and keys have a limit on their length, and every token has its own attention sink and output gate.
- Block residuals: each group of 6 layers keeps its own sum. Each layer reads its input as a learned mix of these sums.
- Passes 2 and 3 of the loop start again from the state after layer 5, and gates mix in messages from the previous pass. Each pass has its own KV cache.

Thinking Machines publishes no inference code. Hugging Face transformers v5.24.1 has a port of the model, `models/inkling2_loop`. At load time, it decodes the experts to the model's dtype. It runs the experts with 16-bit inputs. The quantization file of the release asks for NVFP4 inputs with the "four over six" scale rule, which only NVIDIA hardware computes.

The Metal headers of Xcode 27.3 beta 2 (MacOSX 27.3 SDK) give these facts:

- `MPPTensorOpsMatMul2d.h` lists FP4 E2M1 and FP8 E4M3 inputs, paired with half or with the same format.
- In `MPPTensorOpsMatMul2dImpl.h`, a tensor with a scale plane must use `metal_fp8_ue8m0_format` scales, 32 values per scale along the inner dimension (`static_assert`).

## Decision

1. matmul2d cannot read the NVFP4 experts as stored, because their scales are E4M3 and cover 16 values. The NVFP4 kernels decode the codes and scales to half first. A code times its E4M3 scale is exact in half precision. The float32 factor of each expert multiplies the sum, not each weight.
2. The MXFP8 experts fit matmul2d as stored: E4M3 values with E8M0 scales per 32 values. This is the path of the MXFP4 experts of gpt-oss (ADR-028).
3. The reference for the fixtures and the layer gates is the `inkling2_loop` port of transformers v5.24.1, pinned in the `fixtures` dependency group. Later versions changed the port, and the pin keeps the fixtures reproducible.
4. The experts get 16-bit inputs on the GPU and float32 inputs in the CPU reference, as in transformers. The engine does not copy the NVFP4 rounding of the inputs.
5. The engine runs the text model only. The vision tower stays in the checkpoint, and the repack leaves it out. The drafter waits, as ADR-041 decides for every drafter.

## Alternatives Considered

- Convert the NVFP4 scales to E8M0 in the repack. The repack never changes a weight value, and an E4M3 scale is not a power of two.
- Fold the scales into the input. A scale belongs to one row and 16 columns of a matrix, so the input cannot carry it.
- Copy the NVFP4 rounding of the inputs. It is closer to the model's training on NVIDIA hardware, but no public code runs it on the CPU to check a port against. Apple GPUs have no FP4 arithmetic to make it faster.
- The SGLang port as the reference. Its main branch has no support for the loop of Inkling-2-Mini.

## Consequences

- The NVFP4 matmul kernel needs a decode step into threadgroup memory before matmul2d. It is new kernel work and needs the owner's approval.
- An MXFP8 expert takes 1.83 times the bytes of an NVFP4 expert. The repack and the slot pool must handle two record sizes.
- The loop runs the attention weights of layers 6 to 17 three times. For example, one token reads about 2.6 GB of BF16 attention weights in all 48 layer passes. That is more than the 1.84 GB of experts that the token reads.
- If a reference for the four-over-six inputs appears, the quality test of a later step can compare the engine with it.
