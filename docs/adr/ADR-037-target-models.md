# ADR-037: Target models after gpt-oss-20b

Date: 2026-11-21
Status: Accepted

## Context

gpt-oss-20b is the development model. Milestones 1 to 7 are done on it, and the comparison with other engines (ADR-035) ran on it. On 2026-11-21 the owner asked to aim at the models that people ask for, and named DeepSeek, Kimi, GLM and Inkling 2. The owner also declined an 8-bit mode for gpt-oss-20b's dense weights.

The design doc names DeepSeek-V4-Flash as the stretch goal (milestones 8 and 9). Its non-goals leave out every model without official MXFP4 or FP8 weights.

A web search on 2026-11-21 read the Hugging Face cards, configurations and file listings of the newest DeepSeek Flash and Thinking Machines models. The sizes below are the sums of the safetensors files.

| Model | Released | Total / active parameters | Layers, experts | Official weight formats | Size |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V4-Flash | 2026-04-24, preview | 284B / 13B | 43, 256 routed (6 per token) and 1 shared | Experts FP4 E2M1 with one E8M0 scale per 32 values (the MXFP4 layout). Attention and shared expert FP8 E4M3 with 128 x 128 block scales. Embeddings and output head BF16 | 159.6 GB |
| DeepSeek-V4-Flash-0731 | 2026-07-31, the official release | The same, plus a DSpark module | | The same | 166.9 GB |
| DeepSeek-V4.1-Flash | 2026-09-10 | 552B, plus 196B of n-gram tables / 8B to 16B | 40 in an encoder and a decoder, 384 routed (6 per token) | The same expert format. FP8 with 32 x 32 block scales | 510.3 GB |
| Inkling-2-Mini | 2026-11-20 | 26.4B / 3.4B | 24, 128 routed (8 per token), layers 6 to 17 run three times | Experts NVFP4: FP4 E2M1 with one E4M3 scale per 16 values. MXFP8 in the last layers | 20.2 GB |
| Inkling-2-Small | 2026-11-12 | 594B / 17B | 48, 384 routed (8 per token) | As Inkling-2-Mini | 393.5 GB |
| Inkling-Small | 2026-07-27 | 276B / 12B | 42, 256 routed and 2 shared | BF16 | 531.9 GB |
| Inkling | 2026-07-15 | 975B / 41B | 66, 256 routed and 2 shared | BF16 | 1,904.8 GB |

mini-infer's architecture docs give GLM-5.2 about 753B parameters (about 785 GB in FP8) and DeepSeek-V4-Pro 862 GB. The development Mac has 24 GB of RAM and about 720 GB free on its SSD.

## Decision

1. gpt-oss-20b stays the development model and the reference of the regression gates. It gets no format of its own: no 8-bit mode for its dense weights.
2. The targets, in this order:
   1. DeepSeek-V4-Flash, from the `0731` checkpoint (milestones 8 and 9). It is the official release, ds4 runs only this checkpoint (design doc, benchmark scenario 3), and mini-infer ports V4 for the layer fixtures. It is larger than the RAM of every Mac up to 128 GB, so it tests the engine's claim.
   2. Inkling-2-Mini, as a new milestone 10. It is small enough to run on a 24 GB Mac with a light expert cache. It brings the NVFP4 format and Thinking Machines' attention.
   3. Later, on Macs with more RAM or for the stretch: DeepSeek-V4.1-Flash and Inkling-2-Small.
3. The engine reads every format that a model's official release uses: MXFP4, NVFP4, MXFP8, FP8 with block scales, and BF16. It still never re-quantizes a weight. This replaces the non-goal "models with no official MXFP4 or FP8 weights".
4. A BF16-only release is not a target. Its experts read twice the bytes of a 4-bit release, so streaming is slow. Inkling and Inkling-Small are BF16 only. Their NVFP4 repositories quantize only the routed experts of the BF16 release. They count as quantized builds, not as releases, until an ADR looks at them.
5. Scenario 1 of the engine comparison compares engines that read the same bytes per token. Against a build that reads fewer bytes, the table gives the bytes and the share of each build's own ceiling (ADR-035).
6. Each download needs the owner's approval: DeepSeek-V4-Flash-0731 is 167 GB, and Inkling-2-Mini is 20 GB.

## Alternatives Considered

- DeepSeek-V4.1-Flash first. It is the newer model, but it changes most primitives: an encoder and a decoder, new attention with shared KV across layers, n-gram tables, and a vision tower. It is 510 GB, and the repack has no room for a second copy on this Mac. mini-infer has no port of it.
- Inkling-2-Mini first. It is the quickest real model to run, but mini-infer has no port of Inkling 2, so its layer gates need another reference. Its NVFP4 format and its new primitives come on top of that.
- GLM-5.x or Kimi K3. They do not fit on this Mac's SSD, so nothing here can test them.

## Consequences

- The design doc's goals, non-goals, model table and milestones follow this ADR.
- Milestone 8 starts with the 0731 checkpoint. Its DSpark module drafts several tokens, so lever 2 of the speed roadmap can use it later.
- NVFP4 needs a decode path of its own. Its scales are E4M3 per 16 values, and each expert also has an F32 scale. Before milestone 10, an ADR must check what matmul2d accepts for such scales.
- The prompt passes and the expert matmuls of the speed roadmap serve every target, because all of them are mixture-of-experts models with 4-bit experts.
