# ADR-056: The V4 expert cache warms up at start and gives memory back when RAM is short

Date: 2026-11-23
Status: Accepted

## Context

The owner used `macinfer chat` for real work for the first time (ADR-055). The answers were right, but the speed changed a lot from turn to turn: 5.5 to 6.1 tokens/s at first, then 3.0 tokens/s. One question of 15 tokens took 45.7 s to read. During a Gather video call, the same two questions with the automatic cache of 8.88 GB gave these results on the M5 Pro:

| Cache | First question, 5 tokens | First answer | Answer of 200 tokens | Swapped in and out |
| --- | --- | --- | --- | --- |
| Automatic, 8.88 GB | read in 6.2 s | 1.9 tokens/s | 0.4 tokens/s | 31 GB in, 33 GB out |
| 4 GB | read in 1.2 to 1.5 s | 6.0 tokens/s | 5.0 to 5.1 tokens/s | 0.3 to 0.9 GB in |

The automatic cache fills the working set that Metal recommends. With the fixed weights, the engine then holds about 17 GB of the 24 GB, and macOS itself wires about 2.3 GB. Other apps that keep using their memory get too little room. On an idle Mac, the same automatic cache is the fastest choice. With all apps closed, the six questions of the owner's chat took 314 s with the automatic cache. With 4 GB they took 412 s, for the same answers.

Two more findings came from the swap counters:

- The slow first question was the start's own swapping. When the first command buffer runs, Metal makes the memory of a residency set resident. On the M5 Pro with a few apps open, macOS moved 2.6 GB of other memory to swap. That was in the first 30 s of the chat. "hello" took 6.9 s to read. After that, almost nothing was swapped.
- Free memory at start does not show the right cache size. The idle Mac showed 13 GB as free or inactive, but it gave the engine 17 GB. Most of the idle apps' memory went to swap once and was never needed again.

The decode benchmark showed where the time goes under pressure. Next to an app that kept memory in use, the GPU waited 101 ms per token to start the token's 44 command buffers. On an idle Mac it waits 3 to 4 ms. In one run the waits took 239 ms of a 378 ms token, and decode ran at 2.65 tokens/s.

## Decision

1. `GpuRunner::load()` ends with a warm-up: one empty command buffer, and the CPU waits for it. Metal makes the memory of every residency set resident for it, so macOS makes room before the first question, not during it. `GpuRunnerOptions::warm_up` and `bench_v4_decode --no-warm-up` turn it off for comparisons.
2. The slot pool is made of blocks. `StoreConfig::block_bytes` makes each buffer of the pool hold the fewest whole slots that reach it. The V4 runner uses blocks of `kCacheBlockBytes`, 1 GiB. The loan of the longest prompt pass must lie in one buffer (ADR-054). So if that loan is larger, a block has the loan's size. With 2,048-token passes on the M5 Pro, a block is 1.42 GB, and the automatic cache is 7 blocks.
3. `ExpertStore::shrink()` gives one block back to macOS. Only a block whose slots no read fills, no command buffer reads and no loan holds qualifies. Of those, it takes the one with the lowest mean expert score. The table retires the block's slots, so no expert, guess or loan ever uses them again. `SlotPool::give_back()` removes the buffer from the residency set and frees it. The slot indexes stay as they are.
4. The memory watch (`experts/memory_watch.hpp`) decides when. After each decode token, the runner gives it three numbers:
   - the token's wall time,
   - the GPU's launch waits during the token,
   - the swap reads of the whole Mac since the last token (`core/memory_stats.hpp`).

   The watch looks at windows of 16 tokens. If the launch waits take over 30% of the time and macOS reads 1 MB or more from swap, the cache must shrink. After a shrink, 16 tokens do not count, and then a full window must fill again.
5. The runner shrinks at the end of a decode token, where no command buffer runs. The cache keeps at least `kMinCacheBlocks` blocks, 2. A prompt pass is not watched. The cache does not grow back during a run.
6. `macinfer chat` prints a dim line after an answer for each block that went back, and `/stats` shows the cache's size. `--fixed-cache` keeps the size. The chat says that the model is loading before the warm-up.
7. `bench_v4_decode` prints the start's time, the blocks, a timeline of every 32 tokens (speed, launch waits, swap reads, cache size) and each shrink. `--fixed-cache` and `--cache-block-gb` give the behavior before this ADR. `bench_memory_load` plays an app that keeps memory in use: random bytes that do not compress, with `--gpu` as resident Metal buffers.

## Alternatives Considered

- Size the cache from the free memory at start. The idle Mac showed 13 GB free or inactive, so this rule picks about 4 GB, and the idle Mac decodes 25 to 40% slower.
- Only print a warning that tells the user to restart with `--cache-gb 4`. It is simpler, but the user must act, and a call that starts during a chat still makes the answers slow.
- Swap reads alone as the signal. Next to the test apps, macOS read 400 to 1,100 MB from swap every 32 tokens, and the engine still decoded at full speed. The start also swaps on an idle Mac.
- The median of the launch waits instead of their sum. Under pressure most tokens start at once, and a few wait hundreds of milliseconds. In one run the waits took 25% of the time and the median stayed below the limit.
- A lower limit, for example 20% of the time. Next to a test app with 4 GB in use, the waits took 10 to 25% of the time. The fixed cache still decoded at 6.4 to 7.1 tokens/s. A block less costs about as much in misses, and a shrink lasts until the end of the run.
- macOS's memory pressure level. It stayed at "normal" for most of the runs in which macOS swapped hundreds of MB per second.
- A cache that grows back after the pressure. A cache that grows and shrinks can repeat the start's swapping many times. A new chat starts with the full cache.
- Purgeable Metal buffers instead of freed ones. Metal discards their memory at a time that it picks, so the engine does not know which experts are still there.

## Consequences

The runs used the M5 Pro on 2026-11-23, with Xcode 27.3 beta 2 and the release build. Other apps were open as in daily use, except where a line says otherwise.

- The first question is fast. With the warm-up, "hello" was read in 1.0 s and answered at 7.8 tokens/s. Before, it took 6.9 s and 4.4 tokens/s. The start takes 4.2 s on a quiet Mac instead of 2.2 to 3.0 s. With other apps that hold much memory, it takes 13 to 31 s.
- On a quiet Mac, decode keeps its speed. `bench_v4_decode --cache-gb 0 --tokens 128`, two runs each in turn, with the same generated tokens in all four. "Before" is `--no-warm-up --fixed-cache --cache-block-gb 100`, the pool of two buffers of up to 7.14 GB:

| | Before | After |
| --- | --- | --- |
| Start | 1.7 / 1.5 s | 2.1 / 2.1 s |
| Prompt, 64 tokens | 5.00 / 4.84 s | 4.48 / 4.48 s |
| Decode | 129 / 129 ms per token (7.75 / 7.75 tokens/s) | 131 / 129 ms per token (7.65 / 7.75 tokens/s) |
| GPU launch waits | 3.0 / 3.1 ms per token | 3.1 / 3.0 ms per token |

- Under the test loads, the watch did not shrink where a shrink does not help. With the warm-up, the fixed automatic cache decoded at 6.4 to 7.6 tokens/s next to these test apps:
  - 4 GB of random bytes in use,
  - 6 GB of random bytes in use,
  - 1 GB of resident Metal buffers and 4 GB of random bytes in use.

  In those 12 runs the launch waits took at most about 25% of a 32-token window, and the cache kept its size.
- The heavy case came back only once in the test runs: 2.65 tokens/s with 239 ms of launch waits per token, 63% of the time. With an earlier rule, half of 8 tokens had to wait more than 20 ms to start a shrink. In a run with that rule, the cache shrank three times, from 9.10 to 5.67 GB. It decoded at 5.42 tokens/s. A test cannot repeat the video call itself. More resident GPU memory than 1 GB next to the engine was not tried: wired memory near 22 GB crashed macOS on 2026-11-22.
- `DeepseekV4RealGpu.ShrinkingTheCacheKeepsEveryToken` shrinks a 3 GB cache in blocks of 512 MB while it decodes, with a prompt pass between the shrinks. It gets the same 32 tokens as a fixed cache. `ExpertStoreTest.Shrink*` and `MemoryWatch.*` cover the store and the rule.
- A 16 GB Mac has an automatic cache of about one block, so it never shrinks there. The M1 Pro was not measured.
- gpt-oss keeps its pool and its behavior: its runners set no blocks and never call `shrink()`.
- On 2026-11-25, two faster rules were tested: a prompt pass counts as a window, and one decision gives back a block for each block's worth of swap reads. The test had four runs next to a test app with 4 GB in use, and four with the usual apps. The decode speeds were the same with both rule sets, 7.6 to 10.0 tokens/s. The new pass rule never fired, and once the new rules gave back two blocks where one was enough. Earlier that day, 12 runs had started at 1.5 to 5.6 tokens/s and needed four shrinks. Just before them, 9 to 14 Python processes of about 1 GB each had pushed the open apps' memory to swap. The rules of this ADR stay.
