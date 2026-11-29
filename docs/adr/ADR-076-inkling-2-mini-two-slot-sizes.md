# ADR-076: Each Inkling-2-Mini expert format gets a store with slots of its record size

Date: 2026-11-28
Status: Accepted

## Context

The Inkling-2-Mini GPU runner kept all experts in one store, as the DeepSeek-V4 runner does (ADR-052). A slot pool has one slot size: the largest record of the repack. Inkling-2-Mini has two expert formats (ADR-068):

| Layers | Format | Record | Experts | Bytes |
| --- | --- | --- | --- | --- |
| 0 to 19 | NVFP4 | 4,489,216 bytes | 2,560 | 11.49 GB |
| 20 to 23 | MXFP8 | 8,224,768 bytes | 512 | 4.21 GB |

So each NVFP4 expert used a slot of 8,224,768 bytes and left 45% of it empty. 20 of the 24 layers have NVFP4 experts, and the loop runs layers 6 to 17 three times. So 44 of the 48 layer runs of a token read NVFP4 experts. The automatic cache of 14.27 GB on the M5 Pro held 1,734 slots, 56% of the 3,072 experts. A fixed 4 GB cache held 486 slots, 15.8% of them.

The owner's rule of 2026-11-27 keeps Inkling's work out of the shared code. So the shared `ExpertStore` and `SlotPool` stay as they are.

## Decision

1. Each format gets an index of its own: `nvfp4/experts.json` and `mxfp8/experts.json` in the repack folder. Each lists only the layers of its format, with their offsets in `experts.bin`. Its `data_file` is `../experts.bin`. So the two indexes read the same records, and the repack does not change. `inkling2::write_format_indexes()` writes them:
   - `macinfer-repack` writes them after the check of an `inkling2_loop` repack.
   - If a file is missing or lists other layers, the runner writes it at load. So an older repack works without a new run of the repack tool.
2. The runner opens one shared `ExpertStore` from each folder: store 0 for NVFP4, store 1 for MXFP8. Each store's slots have the record size of its format. A store numbers its layers by their place in its index, and the runner maps each model layer to its store and that number.
3. The budget of the expert cache splits in proportion to the bytes of each format's experts. So both stores hold about the same share of their experts.
4. Each store has its own `Prefetcher`. The guess for the next run goes to the store of that run's layer.
5. A prompt pass borrows its buffers from store 0 (ADR-074), and only store 0's blocks grow to hold the longest pass. A hand-off sizes its chunks by the free slots of the layer's own store.
6. When the memory watch asks for memory (ADR-072), the store whose slots hold the larger share of its experts gives a block back first. If it has no block to give, the other store tries. Each store keeps at least 2 blocks.
7. The runner opens one store for all layers in three cases:
   - `GpuRunnerOptions::two_slot_sizes` is off. `bench_inkling2_decode --one-slot-size` turns it off.
   - A store's part of the budget cannot hold two steps' experts, the guesses and one slot per layer.
   - The indexes cannot be written, for example in a read-only folder.
8. `GpuRunner::store()` becomes `store_count()` and `store(i)`. The statistics, the slot count and the cache's bytes sum over the stores.

## Alternatives Considered

- Slots of two sizes in the shared `SlotPool`, or a shared store that takes an index in memory. Both change shared code that the DeepSeek-V4 and gpt-oss runners use. The owner's rule keeps Inkling out of it.
- One slot of 8,224,768 bytes that holds two NVFP4 experts. The cache policy and the slot table count one expert per slot. That also changes shared code.
- Write the format indexes only in the repack. Then a repack from before this ADR needs a new run of `macinfer-repack`, which reads 15.7 GB again.
- A split of the budget by the layer runs that read each format: 44 of 48 runs read NVFP4. Not tried.

## Consequences

The runs used the M5 Pro on 2026-11-28, with Xcode 27.3 beta 2 and the release build. `bench_inkling2_decode` read a 64-token prompt token by token, then generated 128 tokens greedily. The table gives two rounds of each case, with the builds in turns. Every run gave the same tokens (checksum 2c9d302438556e6e).

| Cache | Slots before | Slots after | Missed before | After | SSD per token before | After | Tokens/s before | After |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 GB, fixed | 486, 16% | 652 + 130, 25% | 15.0% | 9.3% | 657 to 659 MB | 391 to 394 MB | 14.0, 14.5 | 16.8, 18.3 |
| 6 GB, fixed | 729, 24% | 978 + 195, 38% | 10.3% | 2.7% | 461 MB | 147 MB | 16.9, 16.9 | 25.0, 24.8 |
| Automatic, 14.27 GB | 1,734, 56% | 2,326 + 465, 91% | 2.1%, 1.9% | 0.5%, 0.4% | 124, 114 MB | 31, 22 MB | 16.6, 23.0 | 24.1, 29.0 |

- With 4 GB, decode is about 1.24 times as fast, and with 6 GB about 1.48 times. A token waited 35 ms for the SSD with 4 GB and now waits 21 ms. With 6 GB it waited 25 ms and now waits 7 ms.
- The automatic cache ran with the memory watch. Other apps used memory during these runs, so the watch gave blocks back in every run: down to 8.6 to 10.0 GB before and 11.5 to 13.2 GB after. The speeds of these runs vary more than those of the fixed caches.
- A prompt of 1,024 tokens in one pass into an empty 8 GB cache takes 2.08 s after and 2.09 to 2.10 s before. Both read 27.76 GB from the SSD. Each run of a pass needs almost all experts of its layer. Between two runs of a loop layer, the 11 other loop layers touch about 1,400 experts, more than the 1,304 slots of store 0.
- With the automatic cache, the same pass read 15.42 GB before and 15.35 GB after. In four rounds it took 1.90 to 3.33 s before and 1.75 to 2.02 s after. The two slowest runs came first in their rounds. In the rounds with the other order, the builds took the same time. So prompt passes keep their speed.
- The real-weight shrink test starts with 3.22 GB in two stores. The stores gave 8 blocks back and kept 1.28 GB, with the same tokens as a fixed cache.
- `--one-slot-size` gives the old store: 486 slots, 15.0% missed and 14.2 tokens/s with 4 GB.
- Each store has its own reader with 4 threads on the same `experts.bin`. A token reads from store 1 only in its last 4 runs, so the readers seldom read at the same time.
- The small test model has NVFP4 records of 16 KiB and MXFP8 records of 32 KiB, so its tests run both stores. Two stores give the same bits as one store in decode, in prompt passes with half and with float inputs, and while both stores shrink.
- The M1 Pro was not measured. Its expert cache has about 4 GB, so the 4 GB row is the closest case.
