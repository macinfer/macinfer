# ADR-068: The Inkling-2-Mini repack keeps one record size per format

Date: 2026-11-26
Status: Accepted

## Context

The streaming engine loads an expert with one read: the repack writes each expert as one record of `experts.bin` (design doc: Expert streaming, "On-disk layout", ADR-046). Inkling-2-Mini stores its experts as gpt-oss does: one tensor per layer and part, with the expert as the first dimension. In the release file, the scales of a layer sit gigabytes away from its codes. For example, layer 0 has its gate and up codes at 9.21 GB and their scales at 3.86 GB. Every expert tensor starts 10,336 bytes after a 16 KiB boundary.

The experts of layers 0 to 19 are NVFP4, and the experts of layers 20 to 23 are MXFP8 (ADR-066). Both formats use the same part names: `w13_weight` and `w13_weight_scale` for the gate and up matrix, `w2_weight` and `w2_weight_scale` for the down matrix. The dtypes and the sizes differ. The parts of an NVFP4 expert take 4,478,976 bytes, and the parts of an MXFP8 expert 8,211,456 bytes. An NVFP4 matrix also has a factor per expert: `amax[expert]` divided by one `outer_scale_denominator`.

The release file also holds the vision tower: 422 tensors, 0.64 GB. The drafter is in `mtp.safetensors`, which the index of the release does not list.

## Decision

1. A record holds the four parts in the order of use: `w13_weight`, `w13_weight_scale`, `w2_weight`, `w2_weight_scale`. The parts keep their bytes as stored. The gate and up rows stay interleaved, and an NVFP4 byte keeps its two codes, low nibble first.
2. Each layer gets the record size of its format. The expert index already gives each layer its own parts and record size (ADR-046). So the repack needs no new file format, only a spec with the part names.
3. The NVFP4 factors go into `fixed.safetensors`: 80 tensors with 20,640 bytes in all. They have 4 bytes per expert, and a record gives each part at least 4 KiB.
4. The vision tower goes into neither output file, because the engine runs the text model only (ADR-066). A later repack can add it.
5. If `model_type` in `config.json` is `inkling2_loop`, `macinfer-repack` picks this spec.
6. The CPU reference can read the experts from the mapped `experts.bin` (`RepackedExperts`). It reads the other weights from `fixed.safetensors`, the NVFP4 factors among them.

## Alternatives Considered

- Read the experts from the release file. That takes four reads in four places for each expert, at offsets that a page-aligned read with `F_NOCACHE` cannot use.
- Give all records the MXFP8 size. Then `experts.bin` grows from 15.70 GB to 25.27 GB. The pool gains nothing, because it already uses the largest record as its slot size.
- Put the NVFP4 factors into the records. That adds two parts of 4 KiB to each NVFP4 record for 8 bytes of data. The factors take 20 KB in RAM.
- Split the interleaved gate and up rows into two parts. The repack never changes the order of the bytes, and the kernels decide their input layout (ADR-046).

## Consequences

Measured on 2026-11-26 on the M5 Pro, release build, Xcode 27.3 beta 2:

| Output | Size |
| --- | --- |
| `experts.bin`: 3,072 records | 15.70 GB, 0.033 GB of it alignment |
| NVFP4 record, layers 0 to 19 | 4,489,216 bytes |
| MXFP8 record, layers 20 to 23 | 8,224,768 bytes, the slot size |
| `fixed.safetensors`: 726 tensors | 3.22 GB |
| Tensors left out | 422, the vision tower |

- The repack and its byte check together took 30 s and 76 MB of memory. Every byte matches the release file.
- The fixed weights take 3.22 GB. Attention takes 1.31 GB, the embedding 0.93 GB and the output head 0.93 GB. The message gates of the loop take 0.04 GB, the routers 0.01 GB, and the rest less than 0.01 GB.
- On the small model, the repack passes its byte check. Its records have 16 KiB in the NVFP4 layers and 32 KiB in the MXFP8 layers. The whole model gives the same logits from the repack as from the checkpoint, bit for bit.
- On the real weights, the gate of ADR-067 also runs the experts from the repack. In all six gated layers, of both formats, they give the same bits as the experts from the release file.
- The repack takes 18.9 GB next to the 20.2 GB release, in `models/inkling-2-mini/macinfer`.
- The slot pool has one slot size, the largest record. An NVFP4 record fills 55 % of a slot, and 2,560 of the 3,072 records are NVFP4. With one slot size, a cache holds about 45 % fewer NVFP4 experts than its bytes allow. The GPU runner decides how the pool holds the two sizes.
- Next is the GPU runner. It needs an NVFP4 decode kernel (ADR-066), and kernels need the owner's approval.
