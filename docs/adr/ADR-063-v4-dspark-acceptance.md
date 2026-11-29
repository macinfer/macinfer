# ADR-063: DSpark drafts well, but speculative decoding waits for Macs with more RAM

Date: 2026-11-25
Status: Accepted

## Context

The owner wants `macinfer chat` with DeepSeek-V4-Flash to be faster. Faster kernels can give 2 to 4% at most, because the products already run near the memory bandwidth. The next lever is speculative decoding (ADR-041). A drafter guesses the next tokens, and the main model verifies all of them in one pass.

The checkpoint's `mtp.*` tensors are not a one-token MTP layer. They are DSpark (`DSparkBlock` in `inference/model.py`):

- Three stages after layer 42. Each stage is a window layer with its own attention, its own 256 routed experts and its own hyper-connections.
- A block of 5 tokens at once: the main model's next token, then 4 noise tokens. The stages read the mean streams of layers 40, 41 and 42 at the last 128 positions.
- A Markov head adds a bias from the token before each position, so the drafts come one after the other. A confidence head gives one value per draft.

To build speculative decoding, the engine needs four parts:

- The drafter on the GPU.
- Verify kernels for 2 to 6 tokens.
- A rollback of the KV, compressor and indexer state for rejected drafts.
- A cache for the drafter's 768 experts, 10.3 GB together.

That is weeks of work. DeepSeek publishes no acceptance rate for V4-Flash at batch 1. A timing model with an assumed acceptance of 85% per draft gave 0.93 to 1.08 times today's speed on the 24 GB M5 Pro. The acceptance rate decides the result, so the owner asked to measure it before the build.

## Decision

1. The CPU reference gets the DSpark drafter, `src/model/deepseek_v4/dspark.hpp`. `observe()` takes the drafter's input at each position. `draft()` gives the 5 drafts of the block after it, with their confidence values and the experts of each stage.
   - `DsparkWeightStore` reads the `mtp.*` tensors. A stage uses the loader of a layer with the prefix `mtp.<stage>.`.
   - The config reads the `dspark_*` keys and keeps the compress ratios of the stages (`DsparkConfig`).
   - The drafter decodes its dense matrices to float32 once, 3.9 GB for V4-Flash. Its routed experts stay FP4 in the mapped checkpoint.
   - `MoeLayer` runs its routed experts in parallel on the CPU cores. It adds their outputs in expert order, so the bits stay the same.
2. A test compares the drafter with `forward_spec` of the reference. The fixture script makes a small model with 3 DSpark stages and random weights (`dspark_model.safetensors`, `dspark_run.safetensors`). The test reads a 30-token prompt, then drafts in each of 6 decode steps. The drafts are the same tokens, and the logits agree within 8e-6. The stages pick the same experts.
3. `bench_v4_dspark` measures the acceptance in two steps, because the drafter's 3.9 GB do not fit next to the main model in 24 GB.
   - `record` decodes the prompts of `bench/prompts/dspark.jsonl` on the GPU in chat mode, greedily, with cache-aware routing (bonus 0.32). At each position it keeps the drafter's input, the 16 most likely next tokens and a line of a routing trace. The input comes from `GpuRunnerOptions::keep_layer_streams`, so the prompt goes token by token.
   - `draft` replays the drafter on the CPU and compares each draft with the token that the main model decoded at its position.
   - `uv run tools/dspark.py` prints the acceptance per draft, per kind of prompt, with the confidence head, and at temperature 1.
4. The engine does not build speculative decoding for the 24 GB target now. On a Mac with 48 GB or more, it is the largest known lever, and it starts there first.

## Alternatives Considered

- Build speculative decoding on the published numbers. The trace model put the result between 0.93 and 1.08 times today's speed. So the build can make decode slower.
- Measure with real verify passes on the GPU, with a rollback of rejected drafts. That gives the exact acceptance at temperature 1 and the real routing of rejected drafts. But it needs most of the build first, and the drafter does not fit next to the model.
- Run the reference in Python on the real weights. The whole model took 387 s for 304 tokens (ADR-045), so thousands of drafts take days.
- Let the drafter route only to experts in the cache, as cache-aware routing does for the main model. A draft never changes the output, so that is safe, but its cost in acceptance is not measured. Its upper bound on 24 GB is a drafter that reads nothing: at most 1.14 times today's speed in the model below.

## Consequences

Measured on the M5 Pro on 2026-11-25, with Xcode 27.3 beta 2 and the release build. The record holds 16 prompts in four kinds, 703 prompt tokens and 4,829 new tokens, up to 400 per answer. 4,749 blocks have all 5 answers known. Greedy verification accepts the drafts of a block up to the first wrong one. So if a draft of a block is wrong, the table counts every draft after it as wrong.

| Kind | Blocks | Draft 1 right | Draft 2 | Draft 3 | Draft 4 | Draft 5 | Tokens per pass, 3 drafts | 5 drafts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 4,749 | 86.6% | 84.1% | 82.6% | 82.2% | 81.6% | 3.20 | 4.09 |
| Code | 2,370 | 92.0% | 89.6% | 87.7% | 86.2% | 84.0% | 3.47 | 4.61 |
| Prose | 1,703 | 75.9% | 69.7% | 63.8% | 60.3% | 55.5% | 2.62 | 2.94 |
| Reasoning | 567 | 94.0% | 93.4% | 92.8% | 90.5% | 90.0% | 3.63 | 5.03 |
| JSON | 109 | 100% | 99.1% | 99.1% | 100% | 100% | 3.97 | 5.94 |

- 40.3% of the blocks have all 5 drafts right, and 13.4% have no right draft.
- The confidence head separates right drafts from wrong ones. With a limit of 0.91, a pass verifies the leading drafts at or over the limit: 2.72 drafts on average. It gets 3.48 tokens, and 90.9% of the verified drafts are right. With a limit of 1.57, a pass verifies 2.19 drafts and gets 3.11 tokens, and 96.2% are right.
- `chat` and `generate` sample at temperature 1. Speculative sampling accepts a draft with the main model's probability of it. On the greedy text, that gives at least 3.09 tokens per pass with 3 drafts, against 3.20 for greedy decoding.
- The three stages pick 16 to 18 different experts each per block, 51 together. If none of them is in RAM, a block reads 680 MB.
- The CPU drafter takes 151 ms per block. The speed model below assumes 10 ms on the GPU: the drafter reads about 1.7 GB of weights per block and the output head once.

The timing model of ADR-057 gives the speed. It replays the record's own routing trace with the accepted count of each block. A verify pass reads the experts of all its tokens. A rejected draft is no real token, so its routing is not known. The low bound routes it as a random token of the answer, and the high bound as the main model's own token at its position. The drafter's experts go through the same cache as the main model's. Without drafts, the model gives 9.95 tokens/s, and the engine measured 9.99 (ADR-057).

| Mac | Expert slots | Today | 3 drafts per pass | Drafts by confidence, limit 0.91 |
| --- | --- | --- | --- | --- |
| 24 GB, the M5 Pro | 671 | 9.95 tokens/s | 0.75 to 0.84 times | 0.89 to 0.93 times |
| 48 GB | 2,500 | 15.05 tokens/s | 1.12 to 1.31 times | 1.24 to 1.31 times |
| 64 GB | 3,600 | 15.82 tokens/s | 1.40 to 1.51 times | 1.48 to 1.52 times |

- On 24 GB, the SSD is the limit. A verify pass saves GPU time, but each rejected draft and each drafter expert adds SSD reads. With the confidence rule, a token reads 104 to 109 experts instead of 94.
- On 24 GB, a drafter that reads nothing from the SSD gives 0.89 to 1.00 times with 3 drafts. With the confidence rule, it gives 1.07 to 1.12 times. But on 24 GB, the drafter's experts cannot stay in RAM next to the main model's.
- With more RAM, the GPU becomes the limit, and a verify pass saves GPU time per token. The same build gives 1.2 to 1.5 times on 48 GB and 64 GB.
- Prose drafts are right less often than code drafts. A prose answer gains less than the averages above.
- The record used cache-aware routing (bonus 0.32), the default. The drafter learned the exact model's states, so the exact model can accept a little more. That is not measured.
- The timing model is a script outside the repository, as in ADR-057. Its GPU times and SSD speed come from the M5 Pro. The 48 GB and 64 GB rows only add expert slots. So they are estimates for an M5 Pro with more memory, with the same GPU and SSD.
- The M1 Pro was not measured.
