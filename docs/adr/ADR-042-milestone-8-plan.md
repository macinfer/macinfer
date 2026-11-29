# ADR-042: Milestone 8 builds a CPU reference of DeepSeek-V4-Flash, checked against DeepSeek's code

Date: 2026-11-22
Status: Accepted

## Context

Milestone 8 of the design doc ports the DeepSeek-V4 primitives one at a time. Its exit is a one-layer gate for each V4 layer type against mini-infer fixtures. ADR-037 made DeepSeek-V4-Flash from its 0731 checkpoint the first target model. The owner approved the download (166.9 GB) and this plan on 2026-11-22.

A reading of mini-infer's V4 port gave these facts:

- V4-Flash has four layer kinds. Layers 0 and 1 use window attention only, and route by token ID ("hash routing"). Layer 2 uses compressed sparse attention (CSA, 4 tokens per entry) with hash routing. The even layers 4 to 42 use CSA with scored routing. The odd layers 3 to 41 use heavily compressed attention (HCA, 128 tokens per entry).
- The hidden state has 4 copies ("hyper-connections"). Each layer mixes them with weights from a 20-step Sinkhorn normalization.
- DeepSeek's reference simulates low precision on purpose. Each FP8 matrix product rounds its input to FP8 in blocks of 128 values with power-of-two scales. The window KV goes through an FP8 round trip, and the indexer works in FP4 after a Hadamard transform.
- mini-infer stores no V4 fixtures. Its tests run DeepSeek's reference code live on small models with random weights. No one compared the whole real model with the reference.
- mini-infer's port differs from the reference in three known places: the output type of the compressor's products, where the routing weight applies, and one cast to BF16 before the shared expert's sum.

## Decision

1. Milestone 8 builds a CPU reference first, in `src/model/deepseek_v4/`, as the CPU runner did for gpt-oss-20b (ADR-005). The GPU kernels come in milestone 9. Milestone 8 writes no Metal kernel.
2. The fixtures come from DeepSeek's own reference code, `inference/model.py` of the 0731 checkpoint, run on the CPU in float32. A new script in `tools/fixtures/` replaces the GPU parts of `inference/kernel.py` with CPU versions, adapted from mini-infer's test helpers (`tests/unit/models/deepseek_v4/_v4_reference_helpers.py`). The script reads the reference code before it imports it.
3. Each primitive gets fixtures twice: from a small model with random weights, which is fast, and from one real layer, loaded one layer at a time as for gpt-oss-20b (ADR-014).
4. The port copies every rounding step of the reference: the FP8 inputs of the matrix products, the FP8 round trip of the KV cache and the FP4 indexer.
5. The order of the components:
   1. The configuration, the weight names and formats, and the repack of the 11,008 expert records.
   2. The two RoPE tables.
   3. Hyper-connections with the Sinkhorn mix.
   4. Window attention with the sink.
   5. The compressor.
   6. The Lightning Indexer.
   7. CSA and HCA attention.
   8. The grouped output projection.
   9. Routing, hash routing included, and the experts.
6. The exit: on the real weights, one layer of each of the four kinds matches the reference within the tolerances of mini-infer's parity tests. Each step gets its own commit and test, and the milestone ends with an ADR.
7. The DSpark module and the MTP layer stay out (ADR-041).

## Alternatives Considered

- mini-infer's port as the reference. It is the owner's code and simpler to run, but it differs from DeepSeek's reference in three known places.
- GPU kernels first. Without an exact CPU version, a kernel that differs from the reference has no second implementation to check it against.
- Fixtures of the whole model from a cloud run, as the design doc first planned. One layer at a time on the Mac needs no cloud and worked for gpt-oss-20b.

## Consequences

- The fixture script needs the `fixtures` dependency group (torch) and the downloaded reference code. The real-layer fixtures load one layer, about 3.7 GB, and expand only the experts that the test tokens use.
- The rounding steps must match bit for bit where the reference is exact: round to nearest even, power-of-two scales, the order of the Hadamard transform. Each gets a test of its own.
- The indexer's top-k can tie. The reference does not fix the order of ties, so the gate compares the chosen sets, as mini-infer does.
- The design doc's milestone 8 status changes to "CPU reference first".
