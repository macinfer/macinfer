# ADR-078: The Inkling-2-Mini memory watch also acts during prompt passes

Date: 2026-11-28
Status: Proposed

## Context

The memory watch of ADR-072 gives blocks of the Inkling-2-Mini expert cache back to macOS when RAM is short. The runner gave the watch one sample per decode token, at the end of `forward()`. When ADR-072 was written, the runner read a prompt one token at a time, so the watch also saw the prompt. Since ADR-074, a prompt of 4 tokens or more goes through prompt passes, and the passes never called the watch.

So the cache did not shrink while the runner read a long prompt. In a `macinfer serve` run at 32,768 positions (ADR-077), the whole automatic cache held 12.1 GB, and macOS had 6.8 GB of swap in use. One step at 31.2K positions took 160 s instead of 7 s. ADR-077 now leaves room for the server's state copies, but other apps can still take the RAM. ADR-077 left this item open.

Three facts shaped the work:

- A pass runs each of the 48 layer runs as one attention command buffer and some expert chunks. At the end of a run's hand-off, the CPU waited for the last chunk, so no command buffer runs. The loop of decode has the same kind of point at the end of each token.
- A pass borrows its work buffers from slots of store 0 (ADR-074, ADR-076). `ExpertStore::shrink()` never takes a block that holds a loan, a slot that a read still fills, or an expert that a command buffer still reads.
- The watch's rule counts samples: a window of 16, over 30% of the time in launch waits, and at least 1 MB of swap reads. A layer run of a long pass takes about as long as a decode token. For example, a 1,024-token pass took 2.26 s on the M5 Pro (ADR-074), about 47 ms per run.

## Decision

1. A prompt pass gives the watch one sample per layer run, and one more for the head after the last run. A sample's time goes from the end of the run before, or the pass's start, to the end of the run's hand-off. Its launch waits are those of the run's command buffers. Each one goes from the commit of the attention command buffer, or the opening of a chunk's gate, to the start on the GPU.
2. After each sample, the runner can give one block back, as after a decode token. The watch, its rule and its numbers stay as they are: the shared `MemoryWatch` with the configuration of ADR-072. Decode tokens and layer runs go into the same window.
3. During a pass, store 0 keeps its minimum of experts on top of the lent slots. The minimum of ADR-072 is 2 blocks and at least the experts of two steps. When the runner picks the store that gives a block first, the lent slots do not count in store 0's share.
4. A timing that arrives after its command buffer's wait counts at the next run. At the end of a pass the CPU waits for the last timing, as before.
5. `PromptProfile::launch_seconds` holds the passes' launch waits. `CacheShrink::prompt` marks a shrink in the middle of a pass, and its position is then the tokens before the pass. `bench_inkling2_decode` prints these shrinks, the passes' launch waits and macOS's swap reads during the prompt.
6. Only the Inkling runner changes. The DeepSeek-V4 runner and the shared code stay as they are (the owner's rule of 2026-11-27).

## Alternatives Considered

- One sample per pass. A pass of 2,048 tokens is one sample, so a window of 16 needs 16 passes, about 30,000 tokens. ADR-056 tested a rule for DeepSeek-V4 on 2026-11-25 in which a whole pass counted as a window, and it never fired.
- One sample per expert chunk. Between two chunks the chunk before can still run, and a chunk that waits at its gate holds its slots. The runner must then wait for the GPU to shrink, which costs time on every chunk.
- A window and a settle time of their own for passes, for example 4 runs. A shrink lasts until the end of the run, and ADR-056 found that faster rules gave back blocks where one was enough. The samples already cover about the same time as decode tokens.
- Shrink only between passes. A prompt of 3,000 tokens is two passes, so the watch gets one chance, and its window never fills.

## Consequences

The runs used the M5 Pro on 2026-11-28, with Xcode 27.3 beta 2 and the release build. "Before" is the build of ADR-077 (5cf8ad5), and "after" is this ADR. The two builds ran in turns. `bench_inkling2_decode` read the first 1,304 tokens of `tests/data/inkling-2-mini/layers.safetensors` into a cache that started empty, then decoded greedily.

- With a fixed cache, the passes keep their speed. The cache had 8 GB, and the runs decoded 32 tokens:

| Passes | Runs per build | Before, median | After, median |
| --- | --- | --- | --- |
| One pass of 1,304 tokens | 5 | 2.32 s | 2.31 s |
| Passes of 256 tokens | 18 | 5.635 s | 5.635 s |

  All 46 runs gave the same tokens, checksum fbdbaa11b884ab5a. In 7 runs of the passes of 256 tokens, 4 after and 3 before, the expert waits took 0.3 to 1.1 s longer. In blocks of three runs per build, these slow runs followed the time and not the build. Decode after the one-pass prompt kept its speed: 15.7 tokens/s in both builds.
- Next to `bench_memory_load` with 8 GB of random bytes in use, the automatic cache of 14.18 GB, passes of 256 tokens and 64 decode tokens:

| Round | First | Prompt, before | Prompt, after | Decode, before | Decode, after | Shrinks in the passes, after |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | before | 10.23 s | 5.17 s | 17.55 tokens/s | 21.07 tokens/s | 1 |
| 2 | after | 18.35 s | 5.59 s | 6.36 tokens/s | 20.54 tokens/s | 2 |
| 3 | before | 134.95 s | 101.15 s | 0.78 tokens/s | 17.81 tokens/s | 6 |
| 4 | after | 13.28 s | 5.80 s | 10.78 tokens/s | 18.58 tokens/s | 1 |

  - The after build was faster in all 4 rounds, also when it ran first. A quiet Mac reads the same prompt in about 5.6 s with a fixed 8 GB cache.
  - In the before build, the CPU waited 7.9 to 57.3 s for expert chunks to start and end. The cache kept its whole size through the prompt, and its first block went back only after 16 decode tokens.
  - The after build read more from the SSD: 31 to 53 GB against 19.9 GB. A cache with one block less holds fewer experts from one pass to the next.
  - Round 3 started right after a test run of another project, with 0.25 GB of free RAM. macOS read 83 GB back from swap during the after build's prompt. The watch gave 6 blocks back, from 14.18 to 8.62 GB, but the prompt still took 101 s. One block per decision and 32 runs between decisions are slow for such a case.
- Next to `bench_memory_load` with 6 GB in use, the runs read the prompt in one pass, for 3 rounds. Each run of the after build gave one block back in the pass, at 31 to 49% of launch waits. The prompt took 2.94 to 3.30 s after and 2.89 to 3.34 s before. The test app's own memory went to swap early, so it put little pressure on the prompt.
- The tests:
  - `Inkling2Prompt.ShrinkingDuringAPassKeepsEveryToken` reads the small model's prompts in passes of 8 tokens while RAM counts as short after every run. The cache of 8 blocks starts to shrink in the first pass. It keeps 3 blocks during the passes and 2 blocks in the decode steps. The logits are the same bits as with a fixed cache.
  - `Inkling2Prompt.BothStoresShrinkDuringAPass` does the same with two stores, and both give blocks back in the first pass.
  - `Inkling2RealGpu.ShrinkingTheCacheKeepsEveryToken` now shrinks a 3.22 GB cache 9 times, 8 times in prompt passes, to 1.08 GB. It gets the same 32 tokens as a fixed cache.
- The serve step of ADR-077 that took 160 s was not repeated. Its pieces of about 3,000 tokens are two passes of about 49 runs each. So the watch can now give up to 3 blocks back during such a piece.
- The M1 Pro was not measured.
- Next: a faster rule during passes, for example more than one block per decision when the launch waits take most of the time. ADR-056 found no gain from faster rules for DeepSeek-V4 decode, but the passes of round 3 were not tested with them.
