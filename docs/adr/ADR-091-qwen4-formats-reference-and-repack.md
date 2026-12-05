# ADR-091: Qwen 4 runs from its FP8 release

Date: 2026-12-05
Status: Accepted

## Context

Qwen released Qwen4-35B-A3B on 2026-12-03, in BF16 (113.6 GB) and in FP8 (60.2 GB). On 2026-12-04 the owner chose to add it as milestone 11. The owner also set a rule: new kernels are allowed, but the kernels of the other families must not change.

The model differs from the other families. Of its 40 layers, 30 are Gated DeltaNet layers, which keep a running state instead of keys and values. The other 10 use a sparse attention that reads at most 2,048 earlier positions. Layer 1 adds an n-gram table of 20.5 GB, of which a token reads 2 KB. In the FP8 release, each expert has one float32 scale per block of 128 x 128 weights. The DeepSeek-V4 kernels read only power-of-two scales.

## Decision

1. MacInfer runs Qwen 4 only from its FP8 release. The repack copies the FP8 weights and their scales as they ship. MacInfer does not quantize the BF16 release.
2. Qwen 4 has its own files for its model, kernels, chat format and conversation. It uses the shared engine code without changes. ADR-093 records the shared code that Qwen 4 added.
3. A CPU reference, ported from transformers 5.26.0, gives the values that the GPU code must match, as in milestones 8 and 10.
4. `macinfer-repack` writes the n-gram table into its own file, `ngram.safetensors`. The engine keeps `fixed.safetensors` in RAM, so that file stays small.
5. `macinfer pull` knows the release as `qwen4-35b-a3b-fp8`, at commit `4d35041fcd01`. If a Qwen 4 repo has no FP8 weights, pull stops before the first weight file.

## Alternatives Considered

- Quantize the BF16 release. The code rules forbid new weight values, and the download is 113.6 GB.
- Keep the n-gram table in `fixed.safetensors`. That file then grows from 5.65 GB to about 26 GB, and the engine keeps it in RAM.
- Change the DeepSeek-V4 FP8 kernels for the new scales. A change risks their speed.

## Consequences

The numbers come from the M5 Pro (24 GB), macOS 27.2.1, Xcode 27.3 beta 2 and the release build.

- Small model: every layer matches transformers within 2e-5, and the logits match within 1e-4.
- Real layers 0, 1, 3 and 39 match transformers within 8.5e-6 at 2,400 tokens.
- The repack takes 58.5 GB: `experts.bin` 32.38 GB, `fixed.safetensors` 5.65 GB and `ngram.safetensors` 20.48 GB.
- Not done: the real-layer test data is not on the GitHub Release yet. The vision tower and the `mtp.*` layer are not supported.
