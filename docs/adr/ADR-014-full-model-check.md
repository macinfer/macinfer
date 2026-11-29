# ADR-014: Check the whole model against transformers on the Mac, one layer at a time

Date: 2026-11-16
Status: Accepted

## Context

The design document's correctness table has a "full model, teacher forced" level. For a fixed token sequence, it compares the logits of the engine with a reference. The gate is a cosine similarity of at least 0.999 and the same top token at every step. It planned the reference as one cloud GPU run, because transformers needs about 40 GB for gpt-oss-20b in bf16.

Until now, only layers 0 and 1 were checked against transformers (ADR-005). The CPU runner is the reference for the Metal kernel tests. A fault in one of the other 22 layers, the final norm or the output head can hide kernel faults later.

## Decision

1. `tools/fixtures/make_gpt_oss_layer_fixtures.py --all` runs transformers' own `GptOssDecoderLayer` for all 24 layers, one after the other, in float32. Each layer gets the output of the layer before it. Then the script runs the final norm and the output head. Only one layer's weights are in memory at a time, about 5 GB in all. The run takes 3 minutes on the M1 Pro and writes 175 MB to `tests/data/gpt-oss-20b/model.safetensors`, which git ignores: the hidden state into every layer, each layer's experts, and the logits of 160 tokens.
2. A new test, `GptOssModel.MatchesTransformersOnTheWholeModel`, checks three things:
   - Every layer on transformers' input, with the one-layer gate: a cosine similarity of at least 0.9999 for every token, and the same experts. A fault here belongs to one layer.
   - The output head on transformers' last hidden state, with the same gate.
   - The whole model run token by token on its own, as `generate` runs it, with the full-model gate: a cosine similarity of at least 0.999 and the same top token at every step. Here the errors of all layers add up.
3. `CpuRunner::run_head()` runs the final norm and the output head on one hidden state, for the test.
4. A debug build (sanitizers, no optimization) checks the first 16 tokens, in about 2 minutes. The release build checks all 160 tokens, in about 50 seconds. The two-layer test still covers the sliding window in both builds.

Results on the M1 Pro, release build, 160 tokens of `bench/prompts/p1024.txt`:

| Check | Worst cosine similarity | Largest difference | Tokens that differ |
| --- | --- | --- | --- |
| Each layer on transformers' input | 0.99999999994 (layer 17) to 1 | 0.066, on values up to 41,800 | 0 with other experts, in all 24 layers |
| Output head on transformers' last hidden state | 0.999999999999 | 0.000068, on logits up to 21.6 | |
| Whole model on its own | 0.999999999859 | 0.00036, on logits up to 21.6 | 0 with another top token |

From layer 6 on, a few channels of the residual stream reach about 41,800, against values below 250 before. The runner follows them with the same relative error as the small values.

## Alternatives Considered

- One cloud GPU run of the whole model, as the design document planned. It needs a 40 GB GPU and a copy of every fixture back to the Mac. A reference built one layer at a time gives the same logits for the same inputs, with no cloud.
- The full model in transformers on the Mac. It does not fit in 16 GB.
- Only the whole-model logits. They show that something is wrong, but not where. The per-layer part names the layer.

## Consequences

- The CPU runner now matches transformers on every layer, the output head and the whole model. The kernel tests can use it as their reference.
- The release test suite takes about 50 seconds longer, and the debug suite about 2 minutes longer.
- If the V4-Flash reference code runs on the CPU, the same method can check V4-Flash later, one layer at a time.
- The greedy-generation level of the table (the same first 64 tokens on 10 prompts) is still open.
