# ADR-072: The Inkling-2-Mini expert cache gives memory back when RAM is short

Date: 2026-11-27
Status: Accepted

## Context

ADR-070 gave `chat` and `generate` a fixed expert cache of 6 GB for Inkling-2-Mini. The automatic cache fills the GPU's working set, and the Inkling runner had no way to give memory back. On the M5 Pro the automatic cache is 14.27 GB, 91% of the 15.70 GB of experts. On a quiet Mac it decodes almost twice as fast as 6 GB. Next to apps that keep their memory in use, macOS swaps, and decode slowed down to 3.2 tokens/s (ADR-069).

The DeepSeek-V4 runner solved the same problem with a memory watch (ADR-056). Its pool is made of blocks. After each token, the watch looks at the GPU's launch waits and at macOS's swap reads. When RAM is short, the runner gives one block back to macOS. The watch, `ExpertStore::shrink()` and the memory counters are shared code.

Before this ADR, a run of `bench_inkling2_decode` next to a Docker virtual machine of 8.2 GB gave these results:

| Cache | Start | Prompt, 64 tokens | Decode, 128 tokens |
| --- | --- | --- | --- |
| Automatic, 14.27 GB | 13.8 s | 2.27 tokens/s | 4.88 tokens/s |
| Fixed, 6 GB | 0.5 s | 13.92 tokens/s | 14.79 tokens/s |

With the automatic cache, the GPU waited 266 to 342 ms per token to start the token's command buffers during the first 64 tokens. Then macOS moved the virtual machine to swap, and the same cache decoded at 28.3 tokens/s.

## Decision

1. The Inkling runner gets the memory watch of ADR-056, in its own code. It uses the shared parts as they are: `MemoryWatch`, `ExpertStore::shrink()` and `read_memory_counters()`. Inkling has its own copies of the options, the record of a shrink (`CacheShrink`) and the step after each token (`observe_memory()`). So DeepSeek-V4 does not change.
2. The pool is made of blocks of `kCacheBlockBytes`, 1 GiB. A block holds 131 slots of 8,224,768 bytes, 1.08 GB. The cache keeps at least `kMinCacheBlocks` blocks, 2, and at least the experts of two steps.
3. After each token, the runner gives the watch the token's wall time and the launch waits of its command buffers. It also gives macOS's swap reads since the last token. The watch keeps the rule and the numbers of ADR-056. It looks at windows of 16 tokens. When the launch waits take over 30% of the time and macOS reads at least 1 MB from swap, it asks for a shrink. After a shrink, 16 tokens do not count. The runner shrinks at the end of a token, where no command buffer runs.
4. The Inkling runner reads a prompt one token per pass. So the watch also sees the prompt's tokens. The DeepSeek-V4 runner does not watch its prompt passes.
5. `generate` and `chat` use the automatic cache without `--cache-gb`. `--fixed-cache` keeps its size. `chat` prints a dim line for each block that went back, `generate` prints a line, and the statistics show the cache's size now.
6. `bench_inkling2_decode` prints a timeline of every 32 tokens (speed, launch waits, swap reads, cache size), each shrink, the generated ids and their checksum. `--fixed-cache` and `--cache-block-gb` give the behavior before this ADR.

## Alternatives Considered

- Keep the fixed 6 GB cache. It decoded at a steady 12.3 to 15.2 tokens/s in all runs. With the watch, the automatic cache was faster on average: 21.9 against 15.1 tokens/s with the usual apps open, and 20.4 against 13.1 tokens/s next to a test app.
- A faster rule for Inkling, for example more than one block per decision. ADR-056 tested faster rules for DeepSeek-V4 on 2026-11-25 and found no gain. They were not tried for Inkling.
- One rule that both runners share in the shared code. A change of the rule then changes DeepSeek-V4 too, and the owner wants the models to stay apart (2026-11-27).
- The size from the free memory at start. ADR-056 explains why free memory does not show the right size.

## Consequences

The runs used the M5 Pro on 2026-11-27, with Xcode 27.3 beta 2 and the release build. Each run of `bench_inkling2_decode` read a prompt of 64 tokens and then decoded greedily. "Before" is the build of ADR-070, "after" is this ADR.

- All runs of the same length gave the same tokens: checksum 2c9d302438556e6e for 128 tokens and cf07e388c0923a70 for 256 tokens, with every cache. A shrink changes no token.
- Where the watch does not act, the speed stays the same. With a fixed cache of 6 GB, each build ran five times in turns. The median was 66.10 ms per token before and 66.04 ms after. The two slowest runs after took longer in GPU time or expert waits, not in the CPU's work between tokens.
- With the usual apps open, right after Docker closed, the automatic cache still made macOS swap. Three rounds of 128 tokens, in turns:

| Round | Before, fixed | After, with the watch | Cache at the end, after |
| --- | --- | --- | --- |
| 1 | 18.16 tokens/s | 20.37 tokens/s | 10.77 GB after 4 shrinks |
| 2 | 6.71 tokens/s | 22.34 tokens/s | 12.93 GB after 2 shrinks |
| 3 | 13.26 tokens/s | 23.01 tokens/s | 11.85 GB after 3 shrinks |

- Next to `bench_memory_load` with 6 GB of random bytes in use, four rounds of 256 tokens gave these decode speeds:

| Cache | Round 1 | Round 2 | Round 3 | Round 4 | Mean |
| --- | --- | --- | --- | --- | --- |
| Automatic, fixed (before) | 17.73 | 12.72 | 23.13 | 26.20 | 19.9 |
| Automatic, with the watch (after) | 25.64 | 14.21 | 16.00 | 25.74 | 20.4 |
| Fixed, 6 GB | 13.70 | 13.27 | 12.25 | 13.09 | 13.1 |

  In rounds 1 and 2, the run after came right after the run before, and in rounds 3 and 4 the other way. The run that came second found the memory that the first one gave back, and it was faster in all 4 rounds. So the order of the runs changed the speed more than the watch did. The watch gave back 1 to 7 blocks. In round 2 it went from 14.26 to 7.54 GB in 7 shrinks over 220 tokens.
- The test app suffered too. While an automatic cache loaded next to it, one sweep over its 6 GB took 10 to 31 s. At other times a sweep took less than 1 s.
- Next to the test app, the start of the automatic cache took up to 17.5 s, and the prompt read as slowly as 2.45 tokens/s. With 6 GB, the start took less than 2 s.
- `macinfer generate` with the new default, on a Mac with the usual apps open: the cache gave 3 blocks back during an answer of 70 tokens and kept 10.51 GB.
- The 14th block of the pool holds the rest of the cache, 0.26 GB. When the watch picks it, a shrink gives back only that much.
- `Inkling2Gpu.ShrinkingTheCacheKeepsEveryToken` shrinks the small model's cache from 8 blocks to 2 while it decodes. Its logits are the same bits as with a fixed cache. `Inkling2RealGpu.ShrinkingTheCacheKeepsEveryToken` shrinks a 3.22 GB cache in blocks of 518 MB to 1.09 GB in 4 shrinks. It gets the same 32 tokens as a fixed cache.
- Next: prefetch of the next layer's experts. If the cache holds a smaller part of the experts, prefetch helps most. That happens after shrinks or on a Mac with 16 GB.
