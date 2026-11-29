# ADR-046: The repack writes each DeepSeek-V4 expert as one record

Date: 2026-11-22
Status: Accepted

## Context

The streaming engine loads an expert with one read: the repack writes each expert as one record of `experts.bin` (design doc: Expert streaming, "On-disk layout"). The repack of milestone 2 expects the checkpoint layout of gpt-oss: one tensor per layer and part, with the expert as the first dimension. DeepSeek-V4-Flash stores one tensor per expert and part, 66,048 tensors for its 43 layers. In a shard, an expert's three scale tensors sit 2.97 GB away from its codes, at offsets that are not multiples of 16 KiB. The checkpoint also holds 3 DSpark stages (`mtp.*`). ADR-042 puts the repack of the 11,008 expert records into milestone 8.

## Decision

1. A repack spec names the expert tensors in one of two ways: one tensor per layer and part (gpt-oss), or one tensor per layer, expert and part (DeepSeek-V4). For a part, all experts of a layer must have the same dtype and shape.
2. A V4 record holds 6 parts in the order of use: `w1` (gate), `w3` (up) and `w2` (down), each as its FP4 codes and then its E8M0 scales. The parts keep their bytes as stored. The codes take 4 MiB and the scales 256 KiB, both multiples of 4 KiB. So a record is 13,369,344 bytes with no padding.
3. A spec can leave tensors out of both output files. The V4 spec leaves out the DSpark stages: 4,705 tensors, 768 expert records among them. The engine does not run DSpark (ADR-041), and `fixed.safetensors` stays in RAM. A later repack can add them.
4. `macinfer-repack` picks the spec from `model_type` in `config.json`.
5. The CPU reference can read the routed experts from the mapped `experts.bin` (`RepackedExperts`) and the other weights from `fixed.safetensors`.

## Alternatives Considered

- Read the experts from the checkpoint. That takes two reads in two places per expert, at offsets that a page-aligned read with `F_NOCACHE` cannot use.
- Repack the DSpark experts as 3 more layers of records. That adds 10 GB that nothing reads yet.
- Change the byte order inside a part, for example tiles for the GPU. The repack never changes a value, and the kernels of milestone 9 decide their input layout. For gpt-oss, `matmul2d` takes the stored MXFP4 layout as it is (ADR-028).

## Consequences

Measured on 2026-11-22 on the M5 Pro, release build:

| Output | Size |
| --- | --- |
| `experts.bin`: 11,008 records | 147.17 GB, no alignment bytes |
| `fixed.safetensors`: 1,564 tensors | 8.85 GB |
| Tensors left out | 4,705 |
| Record and slot size | 13,369,344 bytes |

- The repack and its byte check together took 181 s and 100 MB of memory. Every byte matches the checkpoint.
- The fixed weights take 8.85 GB: attention projections and norms 4.60 GB, shared experts 1.08 GB, embedding 1.06 GB, output head 1.06 GB, compressors 0.61 GB, the rest 0.44 GB. On a 24 GB Mac they leave less RAM for the expert cache than the 3.6 GB of fixed weights of gpt-oss-20b. Milestone 9 decides which of them stay in RAM.
- On the small model, the repack passes its byte check. The whole model gives the same logits from the repack as from the checkpoint, bit for bit.
- On the real weights, the gate of ADR-044 also runs the experts from the repack. In all four layers they give the same bits as the experts from the checkpoint.
- The repack takes 156 GB next to the 155 GB checkpoint, in `models/deepseek-v4-flash-0731/macinfer`.
- Milestone 8 is done: the CPU reference, the gate of each layer kind, the whole model and the repack. Next is milestone 9: the GPU kernels.
