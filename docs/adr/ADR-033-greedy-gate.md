# ADR-033: The greedy gate compares 10 prompts with golden tokens from the CPU runner

Date: 2026-11-21
Status: Accepted

## Context

The design doc's table of test levels has a greedy level. At temperature 0, the first 64 new tokens must match golden tokens on 10 prompts. A split after a near tie passes, where the two best tokens differ by less than 1e-3. Milestone 3 asks for this gate, and it was the last open gate of milestones 1 to 7 (ADR-014, ADR-020). Until now one prompt checked it: the greedy answer of `p32.txt`, with the CPU runner's answer as the reference (ADR-020).

transformers cannot write the golden tokens on a 24 GB Mac. The whole gpt-oss-20b model in BF16 needs about 40 GB. The full-model check runs transformers one layer at a time (ADR-014). That works for a fixed sequence of tokens, but not for generation, where each new token needs a pass through every layer.

## Decision

1. The CPU runner writes the golden tokens. It matches transformers on the whole model (ADR-014). It computes the same bits on every Mac (ADR-015). Its prompt passes give the same bits as one token per pass (ADR-016).
2. `tests/data/gpt-oss-20b/greedy_prompts.jsonl` holds 10 prompts: `p32.txt`, the code and Italian prompts of the ADR-012 traces, and 7 short new ones. The new ones ask for a fact, a time calculation and a French translation. Others ask for Python code, a list, an explanation for a child and a JSON object. Each prompt runs as a harmony chat with low reasoning effort and the date 2026-11-16 (ADR-018).
3. A new tool, `macinfer-golden` (`tools/golden/`), runs each prompt greedily from an empty KV cache. It writes `tests/data/gpt-oss-20b/greedy_golden.jsonl`: the prompt tokens, the new tokens, and for each new token the second-best token and the gap between the two logits.
4. `generate/greedy_gate` records a greedy run and holds the rule. If the first 64 new tokens of a run are the golden tokens, the run passes the prompt. If the run splits from them once at a near tie, it also passes. At the first different token, the golden gap must be below 1e-3, and the run must pick the golden second-best token. After a split the gate stops comparing that prompt, because the inputs now differ.
5. The gap is measured on the logits, because the sampler picks by logits.
6. `tests/end_to_end/gpt_oss_greedy_test.cpp` runs the gate on three paths of the GPU runner: one token per pass with every expert in RAM, prompt passes with every expert in RAM, and prompt passes with a 2 GB cache. The 2 GB run must also give the steps of the run with every expert in RAM, bit for bit. The test also makes sure that the tokenizer and the chat format still give the golden prompt tokens. A debug build checks 3 prompts and 16 tokens, the release build all 10 prompts and 64 tokens.
7. Prompt passes get the same near-tie limit as the one-token path.

## Alternatives Considered

- Golden tokens from transformers in a cloud run. It adds a cost and a dependency for a check that the CPU runner covers.
- A SHA-256 of the golden answer text, as `bench/day_one.sh` does for `p32.txt`. A hash shows that the text differs, but not where, and not whether the split came at a near tie.
- Run the CPU runner again at each test run. It takes about 35 s in a release build. A stored file also shows a change in the CPU runner itself.
- A wider limit for prompt passes, wide enough for their drift (see below). 29% of the golden tokens have a gap below 1.5, so such a gate excuses a split at almost one token in three.

## Consequences

Measured on 2026-11-21 on the M5 Pro, with gpt-oss-20b and Xcode 27.3 beta 2, release build, on the power adapter:

| Path of the GPU runner | Tokens the same as the golden run | Splits | Largest difference of a gap | Gap at the golden near tie (0.00068) | Test time |
| --- | --- | --- | --- | --- | --- |
| One token per pass, every expert in RAM | 612 of 612 | 0 | 0.00008 | 0.00068 | 26 s |
| Prompt passes, every expert in RAM | 612 of 612 | 0 | 1.49 | 0.0027 | 13.5 s |
| Prompt passes, 2 GB cache | 612 of 612, the steps of every expert in RAM bit for bit | 0 | 1.49 | 0.0027 | 62 s, both runs |

- The French translation stopped at its stop token after 36 tokens. The other 9 prompts gave 64 tokens each, so the gate compares 612 tokens.
- The CPU runner wrote the golden file in 35 s.
- One golden token is a near tie: token 38 of the Italian prompt, with a gap of 0.00068. All three paths picked the golden token there, so no split occurred.
- On the one-token path, every gap stays within 0.0001 of the CPU runner's gap.
- Prompt passes move one gap by 1.49. The half inputs of a prompt pass change the KV cache of the prompt positions, and every new token reads that cache. ADR-031 saw the same effect as router near ties that the half inputs tip. The gate passes today. A later prompt can split on a prompt pass at a wider gap. In that case, look at its router traces first, as in ADR-031. Change the limit only after that.
- With this gate, gpt-oss-20b passes every level of the design doc's test table. The greedy gate takes any model step, so DeepSeek-V4-Flash can use it.
