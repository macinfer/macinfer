# ADR-025: The GPU runner writes the routing trace

Date: 2026-11-21
Status: Accepted

## Context

Milestone 6 tunes the cache policy and prefetch of the GPU runner with the trace simulator. One part of its exit compares the miss rate of a real run with the simulator's miss rate. A fair comparison replays the routing of that same run.

Until now only the CPU runner wrote a routing trace (ADR-012). `macinfer generate --trace` without `--cpu` stopped with an error. Two things were missing on the GPU:

- The router of each layer writes its choice into one buffer, `expert_ids`, and the router of the next layer writes over it. The hand-off path reads the buffer at each hand-off. The resident fast path (ADR-023) runs a whole token as one command buffer, so the CPU sees only the choice of the last layer.
- A trace also holds the rankings of the early routers, one and two layers ahead. The GPU runner does not prefetch, so its plan had no RouterGuess steps.

## Decision

1. A trace path (`GpuRunnerOptions::trace`, `generate --trace`, `bench_decode --trace`) adds the RouterGuess steps to the plan. Each one runs the next layer's router on this layer's hidden state, with the `matvec_bf16` kernel. With a trace, the step also runs the router two layers ahead on the same hidden state, as the CPU runner does. No new kernel is needed.
2. `expert_ids`, `guess_logits` and `guess2_logits` hold one row per layer. Each router writes the row of its own layer. Each early router writes the row of the layer that it guesses for. The hand-off, the `expert_tables` kernel and the CPU read the row of their layer.
3. After each pass, the CPU reads the rows of every layer and writes one line in the format of ADR-012. The resident path and the hand-off path use the same code. A call with several tokens marks them as prompt tokens, as in the CPU runner.
4. Without a trace, the plan has no RouterGuess steps, so decode does the same work as before. The rows per layer cost a few kilobytes of memory, for gpt-oss-20b 24 x 4 ids and 2 x 24 x 32 scores.
5. `generate --profile` still needs `--cpu`.

## Alternatives Considered

- Copy `expert_ids` into a trace buffer after each router. It needs one more command per layer, and rows per layer need none.
- Record a trace only on the hand-off path, and turn the resident path off for it. The trace then comes from another path than the run that it describes. The rows per layer make the resident path work at no cost per token.
- Leave out the guesses two layers ahead. The simulator's `--depth 2` needs them. On the GPU, one layer of lead time is short, so milestone 6 can try depth 2 again.

## Consequences

Measured on 2026-11-21 on the M5 Pro, with gpt-oss-20b and Xcode 27.3 beta 2. The Mac ran on battery power.

| Check | Result |
| --- | --- |
| `p32.txt`, 256 new tokens, `--date 2026-11-16`, every expert in RAM | The golden answer (SHA-256 7c2dc7d7...). The trace has 354 lines, with the same expert choices and guess rankings as the CPU runner's trace of ADR-012 from the M1 Pro. The probabilities differ by at most 0.0001, the last rounded digit. |
| The same with a 2 GB cache, on the hand-off path | The golden answer. The trace has the same bytes as with every expert in RAM. |
| Replay of that 2 GB trace with the run's 150 slots and no prefetch | 19,343 hits, 14,641 misses and 194.06 GB, exactly the counters of the run. The miss rate is 43.1%. |
| `bench_decode`, every expert in RAM, 128 tokens, three pairs of runs | Without a trace 64.2, 67.3 and 67.6 tokens/s. With a trace 63.7, 66.2 and 66.8 tokens/s. |

- Streaming gives the same logits with every cache size (ADR-024), so it also gives the same routing. A trace that the resident path records at full speed is therefore valid for every cache size. For example, the prompt and the 256 tokens of the `p32.txt` trace took about 6 seconds on the GPU runner with every expert in RAM. On the M1 Pro, the CPU runner took about 40 seconds for them.
- Without prefetch, the replay of a run's own trace gives the run's counters exactly. With prefetch, the timing of the reads matters, so milestone 6 must compare the two again.
- With a trace, the CPU writes one line after each token: the GPU idles 0.07 to 0.13 ms more per token, and decode is 1 to 1.6% slower.
- The real prompt `p32.txt` gives more misses than the start of `bench_decode` with a 2 GB cache: 41.4 against 35.1 per token. A comparison of misses must therefore replay the trace of the same run.
- A new test on the synthetic model compares three traces: the resident path's, the hand-off path's and the CPU runner's. They must be the same. The test also makes sure that the early routers change no logit.
