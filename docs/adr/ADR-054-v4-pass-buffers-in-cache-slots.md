# ADR-054: A V4 prompt pass borrows its buffers from the expert cache

Date: 2026-11-23
Status: Accepted

## Context

The prompt passes of ADR-053 need work buffers: 1.44 to 1.47 GB for a pass of 2,048 tokens. The runner made them at load, so the automatic expert cache was 1.4 GB smaller all the time, also during decode. On the M5 Pro it held 575 slots instead of 681, and decode took 142 ms per token instead of 137 to 138 ms.

A 16 GB Mac has less room. ADR-010 requires every Mac from the M1 Pro. Its working set is roughly 10.7 to 12.7 GB. The fixed weights take 7.8 GB of it, the margin 2 GB and the pass buffers 1.4 GB. So the cache gets at most about 1.4 GB, or the model does not load at all.

A pass and decode never run at the same time. While a pass runs, it reads most of the experts once, so a smaller cache costs it little.

## Decision

1. The expert store lends slots out of its cache. `lend()` takes a run of slots that lie next to each other in one buffer of the pool. Only slots that no read fills and no command buffer reads qualify. Of those runs, it takes the one whose experts have the lowest scores. It evicts the run's experts. `take_back()` returns the slots empty. A lent slot is neither free nor owned, so `acquire()` and `prefetch()` never pick it.
2. `GpuRunner::prompt()` borrows the slots for each pass. `layout_pass()` places the buffers of a pass at offsets of one block. The pass takes the largest number of tokens, up to `prompt_pass_tokens`, whose block fits into half of the cache's slots. If the store finds no free run that long, the pass halves. Below `kMinPassTokens`, the prompt goes token by token. After the pass, the slots go back. After an error, they go back only once the GPU is idle.
3. The experts' scratch of a pass holds at most its tokens times the experts per token rows, so a short pass borrows less.
4. During a pass, the expert chunks size themselves by the slots that are not lent.
5. When a miss finds no free or evictable slot but some reads still run, `begin_acquire()` waits for one of them to end and tries again. A guess that nothing uses can then leave. With a 1 GB cache, the guesses for a pass's later chunks filled every slot, and a chunk's acquisition failed. Only slots that command buffers still read make a miss fail, as before.
6. `load()` makes no pass buffers. `bench_v4_decode` prints the largest loan.

## Alternatives Considered

- The buffers at load, ADR-053. They cost decode 3 to 4% on the M5 Pro and most of the cache on a 16 GB Mac.
- Buffers made for each pass and freed after it, next to the full cache. The automatic cache already fills the working set, so 1.4 GB more pushes the GPU allocations past it, and macOS starts to page.
- A smaller pass on small Macs, from a rule per Mac. The loan finds the largest pass that fits without a rule, and it also works with a cache that the user sets.
- More than half of the cache for the loan. The pass's expert chunks need the rest: each chunk holds a third of the slots that are not lent.

## Consequences

The runs used the M5 Pro on the adapter on 2026-11-23, with Xcode 27.3 beta 2 and the release build.

Decode with the automatic cache, a prompt of 8 tokens (token by token in all runs) and the same 64 generated tokens, two rounds:

| Version | Expert cache | Per token |
| --- | --- | --- |
| Pass buffers at load (ADR-053) | 7.69 GB, 575 slots | 142 / 142 ms |
| Lent pass buffers | 9.10 GB, 681 slots | 133 / 134 ms |
| No prompt passes (`--prompt-pass 1`) | 9.10 GB, 681 slots | 132 / 133 ms |

Prompts with an 8 GB cache that starts empty, one run each:

| Prompt | Buffers at load (ADR-053) | Lent buffers | Lent |
| --- | --- | --- | --- |
| 64 tokens | 5.1 s | 4.7 s | 0.08 GB |
| 512 tokens | 8.9 s | 8.7 s | 0.55 GB |
| 1,024 tokens | 9.9 s | 9.7 s | 0.91 GB |
| 2,048 tokens | 10.4 s | 10.3 s | 1.42 GB |

A 2,048-token prompt with smaller caches, as a 16 GB Mac has:

| Expert cache | Passes | Prompt | SSD reads | Largest loan |
| --- | --- | --- | --- | --- |
| automatic, 9.08 GB | 1 | 10.7 s | 138.5 GB | 1.42 GB |
| 2 GB, 149 slots | 2 | 19.8 s | 254.1 GB | 0.99 GB |
| 1 GB, 74 slots | 5 | 38.7 s | 518.0 GB | 0.49 GB |

- Decode has the whole cache again: the runner with prompt passes decodes as fast as the one without.
- The prompts take as long as with the buffers at load, or less. The loan evicts at most 1.42 GB of cached experts at the start of a pass, and the pass reads most experts anyway.
- With a 1 GB or 2 GB cache, a long prompt runs in shorter passes. Token by token, a prompt reads more than 1.9 GB per token from the SSD. That is about 5.5 minutes for 2,048 tokens, even with an 8 GB cache.
- Before the wait of decision 5, the 1 GB run stopped at layer 40 with "no slot ... every candidate is loading or in use".
- The real-weight fixture's 301-token prompt runs in one pass in 7.7 s with a 4 GB cache, within the limits of ADR-045.
- The tests check that each pass gives its slots back. A cache of 8 slots of the small model is too small to lend a pass's buffers. With it, the tests expect a prompt token by token. `ExpertStoreTest` covers the loans, their buffers, and a miss that waits for a guess.
- The M1 Pro was not measured. The 1 GB and 2 GB runs on the M5 Pro stand in for its cache.
