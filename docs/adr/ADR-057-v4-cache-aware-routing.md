# ADR-057: Opt-in cache-aware routing for DeepSeek-V4

Date: 2026-11-23
Status: Accepted

## Context

The owner found `macinfer chat` too slow for daily work at 6 to 7 tokens/s. They chose four levers: better expert prediction, faster kernels, speculative decoding with the MTP layer, and cache-aware routing. Measurements came first, to see what each one can give.

The V4 runner now writes routing traces (`--trace` of `chat` and `generate`). Each line holds four lists per layer:

- the experts of the layer,
- the prefetch's guess, one layer ahead,
- a guess two layers ahead,
- the real router's 16 best candidates with their scores.

On the M5 Pro with the automatic cache of 8.98 GB, two traces of 800 tokens showed these facts:

- A coding answer needs about 122 expert reads per token, a prose answer about 119. Each read is one record of 13.37 MB. At the SSD's speed of 14.1 GB/s, that is about 116 ms of reading per token. The GPU work is about 51 ms per token, and a token took 150 to 167 ms.
- A timing model replays a trace with the cache policy, the GPU time per layer and the SSD speed. It gives 117 to 120 ms per token with perfect guesses, one or two layers ahead. So better guesses can win at most about 20%. More guesses made the model slower, because a wrong guess costs SSD time.
- Today's guesses, one layer ahead, are right for 54.1% of the experts. Guesses two layers ahead are right for 48.9%.
- Two tokens in a row share 37% of a layer's experts, but the cache already serves those. So speculative decoding does not cut the SSD bytes per token. It saves GPU time, and GPU time matters only on a Mac where the GPU is the limit.
- The SSD reader with 4 threads and 4 MiB pieces is the fastest setting. With a pause of 60 s before each run, the default gave 6.68 to 6.70 tokens/s. 8 threads with 2 MiB pieces gave 6.55 to 6.62. Runs without pauses fell from 6.41 to 5.62 tokens/s in 10 minutes, and the SSD's speed during the waits fell from 19.6 to 15.2 GB/s. A hot SSD is the likely cause. Without admin rights, its temperature cannot be read.

The router of V4 picks 6 of 256 experts by score plus bias. Its candidates after the first few lie close together. The median gap between the 6th and the 7th candidate is 0.024, on scores of about 10 to 15. So another expert of almost the same score is often in the cache already.

## Decision

1. `v4_route` takes an optional bonus per expert (`V4RouteParams::has_bonus`, buffer 7). The choice adds it to the score plus bias. The weights stay the chosen experts' own scores. The field reuses the struct's spare word, so its size stays the same.
2. `GpuRunnerOptions::cache_bonus`, 0 by default, turns it on for decode. At the end of the hand-off of layer L, the runner writes the bonus of layer L + 1: the bonus value for each expert that is in a slot, loaded or loading, and 0 for the others. At that moment the cache holds layer L's experts and the guesses for layer L + 1. The next command buffer routes layer L + 1, and it still waits at its gate. `ExpertStore::cached()` gives the experts of a layer that are in slots.
3. A prompt pass keeps the exact router. A pass reads most experts once in any case, and the conversation's context stays the same as without the bonus.
4. `macinfer chat` and `generate` take `--cache-bonus <B>` for DeepSeek-V4. After the measurements below, the owner chose a bonus of 0.32 as the default of `chat` (`kChatCacheBonus`). `chat` says at start which routing it uses, and `--cache-bonus 0` gives the exact model. `generate` stays exact by default, because tests and comparisons need repeatable output.

   Amended on 2026-11-24: the owner chose the bonus of 0.32 as the default of `generate` too (`kCacheBonus`). The owner wants the faster routing wherever people use the engine. The tests and gates set the runner's options themselves, so they keep the exact model, and `--cache-bonus 0` gives it in `generate`. `generate` names its routing on the line of the prompt's size.
5. `bench_v4_decode` gets new options:
   - `--chat <text>` decodes a real answer in the chat format. The continuation of `docs/design.md` soon repeats two tokens and hits the cache far more often.
   - `--cache-bonus` times a bonus.
   - `--compare-bonus` measures what a bonus changes. It reads the same prompt again with the bonus and feeds it the exact tokens. At each position it compares the next-token probabilities with the exact ones. Then a free greedy run goes up to the first token that differs.
   - `--reader-threads` and `--read-chunk-mb` set the SSD reader.

## Alternatives Considered

- The exact router as the default of `chat` too. It is 33 to 50% slower in daily use. The gates of ADR-045 and ADR-047 check the exact model, and they still run with a bonus of 0.
- The exact router as the default of `generate`. This was the first decision, because comparisons with the reference model need its answers. The tests and gates do not use the command line, and a comparison can pass `--cache-bonus 0`.
- Swap only the last pick for a cached expert within a gap. The bonus does the same in one rule, and it also works for the other picks.
- A bonus in prompt passes. A pass reads each expert that its tokens pick once for all of them, so the saving is small. The prompt's logits also change with a bonus.
- More guesses or guesses two layers ahead. In the timing model, both read more and decode slower.
- More reader threads or smaller pieces. Measured above: not faster.

## Consequences

The runs used the M5 Pro on 2026-11-23, with Xcode 27.3 beta 2 and the release build. Each run used the automatic cache, after a pause of 60 s. The prompt is a request for a C++20 CSV parser with GoogleTest tests. Each run decodes 400 tokens greedily from an empty cache:

| Bonus | Decode | Misses | SSD per token | Top token agrees | KL divergence, mean | Free answer differs from |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 6.67 tokens/s | 23.0% | 1.73 GB | 100% | 0 | never |
| 0.02 | 6.93 tokens/s | 20.7% | 1.64 GB | 99.0% | 0.0027 nats | token 84 |
| 0.08 | 7.82 tokens/s | 14.8% | 1.44 GB | 98.8% | 0.0041 nats | token 84 |
| 0.16 | 8.79 tokens/s | 9.4% | 1.25 GB | | | |
| 0.32 | 9.99 tokens/s | 4.2% | 1.08 GB | 98.8% | 0.0078 nats | token 5 |

- A bonus of 0.000001 gives the exact answer for all 400 tokens, with a KL divergence of 0.
- With a bonus of 0.32 the GPU waits 42.5 ms per token for experts instead of 91.5 ms. The GPU's own work stays at 50.6 ms, so it is now about half of each token.
- With a bonus of 0.32 the free answer takes another path after 4 tokens, but it is a correct C++ parser with the same structure. One answer is no proof of quality.
- Prose is more sensitive than code. For the owner's question about the skills of an inference engineer, 400 tokens:

| Bonus | Decode | Misses | Top token agrees | KL divergence, mean | Free answer differs from |
| --- | --- | --- | --- | --- | --- |
| 0 | 6.89 tokens/s | 19.9% | 100% | 0 | never |
| 0.16 | | | 93.5% | 0.027 nats | token 6 |
| 0.32 | 9.60 tokens/s | 4.6% | 92.8% | 0.038 nats | token 6 |

  The model is less sure of the next word in prose: the exact token's mean probability is 0.83, against 0.94 for code. So a small change of the routing changes more words. The free answers are different, but nothing here shows that they are worse. That needs a task benchmark with right and wrong answers. [ADR-059](ADR-059-v4-quality-test.md) adds one: the bonus of 0.32 got as many answers right as the exact model.
- On the real-model test's fixture, a 3 GB cache missed 63% less often with a bonus of 0.32. The top token agreed at 59 of 64 positions.
- With a bonus, the same prompt can give another answer in each run, also with greedy decoding. The bonus depends on what the cache holds, and the cache's contents depend on the moments at which the SSD reads end. Two runs of 64 tokens with a bonus of 0.32 differed from token 5 on. Without a bonus, the answers stay the same from run to run.
- `V4Ops.RouterBonusChangesOnlyTheChoice` checks the kernel. `DeepseekV4RealGpu.CacheBonusMissesLessAndKeepsTheTopToken` checks the runner on the real model, and `RoutingTrace.RouterCandidatesRoundTrip` the trace's new fields.
- Decision 3 did not hold for short prompts until 2026-11-24. A piece of fewer than 16 tokens, or a piece without a slot loan, went through the decode path and got the bonus. So a short turn of `macinfer chat` was routed by what the cache held. Commit 97210ec gives every prompt token the exact router. See [ADR-061](ADR-061-v4-prompt-reuse-between-requests.md).
- On 2026-11-25, a test ranked the prefetch guesses with the bonus too, as the router ranks its choice. With 4 guesses, the misses doubled to 10 to 15%, and the expert waits stayed the same. With 6 guesses, the expert waits fell by 0 to 9%, at most 3 to 4% of a token. Other apps held RAM, so the GPU's busy time moved by up to 30% between runs, and the decode speeds did not show the gain. So the guesses kept their ranking by score alone that morning. Later that day, [ADR-064](ADR-064-v4-guess-predictor.md) ranked them with the bonus together with a learned guess predictor, and that pair reads clearly less.
- The M1 Pro was not measured.
