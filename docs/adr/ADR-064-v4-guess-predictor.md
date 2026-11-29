# ADR-064: V4 expert guesses from a learned predictor, ranked with the cache bonus

Date: 2026-11-25
Status: Accepted

## Context

DeepSeek-V4-Flash on the 24 GB M5 Pro is limited by the SSD. With cache-aware routing (bonus 0.32, ADR-057), a token reads about 1.2 GB of experts. The GPU waits about 48 ms of a 107 ms token for them. The prefetch (ADR-049) starts the reads for layer m during the hand-off of layer m - 1. It guesses the experts with layer m's router on the router input of layer m - 1. It reads the 4 guesses with the highest score.

The owner chose a better predictor as the next speed lever. The timing model of ADR-057 put the ceiling at +18.7%: perfect guesses one layer ahead, ranked with the bonus. It splits into two parts:

- Knowing the scores of layer m. Perfect scores with today's rule of 4 guesses by score gave +7.3%.
- Ranking the guesses with the bonus, as the router ranks its choice. A guess in the cache costs no read. A guess by score alone reads experts that the bonus then makes the router pick, in place of experts that were in the cache.

Earlier that day, a test ranked today's guesses with the bonus. With 6 guesses, the expert waits fell by 0 to 9%. But other apps held RAM, and the decode speeds did not show a gain (ADR-057).

## Decision

1. `GpuRunnerOptions::keep_ffn_inputs` copies each layer's router input at its hand-off. `bench_v4_dspark record --ffn-inputs` writes them for every position of its 16 chat prompts: 704 KB per position, 3.9 GB in all.
2. `tools/guess_predictor.py` fits a correction D of each scored layer's router by ridge regression, with lambda 1000. The input is the router input of the layer before, and the target is the layer's own router logits. The tool writes the matrices G + D in BF16 to `<repack>/predictor.safetensors`, 84 MB for 40 layers. `--check` scores the fit on held-out prompts first.
3. If the file is there, `GpuRunner` loads it (`GpuRunnerOptions::guess_predictor`). The guess of a layer then runs the file's matrix instead of the router's. It costs the same GPU time. The router itself stays the same, so with the exact router the logits stay the same bits.
4. With a cache bonus, the hand-off adds the bonus to the guessed score of every expert in the cache (`GpuRunnerOptions::bonus_guesses`). Then it guesses `experts_per_token` experts, 6 for V4-Flash. The prefetch skips the guesses that are in the cache. Prompt tokens use the exact router, and they keep 4 guesses by score.
5. Both are on by default. `bench_v4_decode --no-guess-predictor --plain-guesses` gives the behavior before this ADR. `macinfer chat` names the predictor on its start line.
6. The predictor is a file of the model, as the repack is. Git does not hold it. The README says how to make it.

## Alternatives Considered

- The previous token's experts as a hint. Two tokens in a row share 37% of a layer's experts, but they are in the cache already. Added to the guessed scores, they left the recall at 61.6%.
- A scale and an offset per expert on today's guess. Recall@4 rose from 55.4% to 56.4%, less than with the ridge correction.
- More training data. With 8, 12 and 14 prompts, the held-out recall@4 was 57.9%, 58.1% and 58.2%. A linear map from layer m - 1 is near its limit. The rest of the information appears only after layer m - 1's experts and layer m's attention run.
- Guesses two layers ahead, or more guesses. ADR-049 measured both: they read more, and decode got slower.
- The bonus ranking alone, without the predictor. The timing model gave +2.9%, and the engine showed 16% fewer reads on the code prompt. With the predictor, it reads less again.
- A nonlinear predictor, for example a small network per layer. Not tried. It needs more data and GPU time per guess, and the linear fit shows how little the input of layer m - 1 holds.

## Consequences

The offline test used the record of 16 prompts: 5,446 positions, 4,743 of them decoded. Each predictor was fitted on 12 prompts and scored on the other 4, four times. Recall@4 counts the exact top 6 of layer m among the 4 best guesses, on decoded tokens:

| Guess | Recall@4 | Recall@6 |
| --- | --- | --- |
| The router of layer m, today | 55.4% | 70.3% |
| Scale and offset per expert | 56.4% | 71.4% |
| Ridge correction, lambda 1000 | 58.1% | 74.4% |

The timing model replayed the same record with 32 candidates per layer:

| Rule | Tokens/s | Reads per token |
| --- | --- | --- |
| Today: router, 4 guesses by score | 10.54 | 87.6 |
| Router, 6 guesses ranked with the bonus | 10.85 | 77.7 |
| Predictor, 4 guesses by score | 10.77 | 85.0 |
| Predictor, 6 guesses ranked with the bonus | 11.17 | 73.7 |
| Perfect scores, ranked with the bonus | 12.51 | 64.9 |

The engine test used the M5 Pro on 2026-11-25, with Xcode 27.3 beta 2 and the release build. `bench_v4_decode --chat --tokens 300 --cache-bonus 0.32` ran with the automatic cache, after a pause of 60 s, in the order old, new, new, old. The two prompts are not in the predictor's training set: a Rust word count with tests, and advice on one-on-one meetings. In these runs, the launch waits stayed at 6 to 8 ms per token:

| Prompt | Rule | Decode | Read per token | Expert waits | Guess recall |
| --- | --- | --- | --- | --- | --- |
| Rust | Before | 8.98 / 9.31 tokens/s | 1.22 / 1.17 GB | 48 / 46 ms | 62% |
| Rust | Predictor + bonus | 9.77 / 9.79 tokens/s | 0.94 / 0.98 GB | 41 / 43 ms | 86% |
| One-on-ones | Before | 8.65 / 8.73 tokens/s | 1.28 / 1.26 GB | 52 / 51 ms | 61% |
| One-on-ones | Predictor + bonus | 9.23 / 9.34 tokens/s | 1.05 / 1.07 GB | 46 / 47 ms | 84% |

- Decode got 6.9% faster on code and 6.8% on prose, with 17 to 20% fewer bytes from the SSD. The timing model had said +6%.
- The recall counts a guess in the cache as right, so it rose from 61% to 85%, but most of that costs no read.
- With a fixed 4 GB cache, prose decoded 6% faster with 8% fewer reads. Code read about as much as before. A small cache holds fewer experts for the bonus to prefer.
- An earlier series with the automatic cache ran during a Gather video call. Its launch waits rose to 150 to 530 ms per token, and its speeds are no result.
- The predictor takes 84 MB of fixed weights, so the automatic cache has 6 slots less.
- With the exact router, the logits stay the same bits. `DeepseekV4Gpu.GuessPredictorChangesOnlyTheGuesses` checks that on the small model, with a predictor that guesses other experts. It also checks that a matrix of the wrong shape stops the load.
- The predictor was fitted on the answers of one model. A new checkpoint needs a new fit. A record that runs with the predictor in place changes the guesses, but not the router inputs that the tool reads.
- The M1 Pro was not measured.
