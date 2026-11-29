# ADR-041: Speculative decoding waits until DeepSeek-V4-Flash runs

Date: 2026-11-22
Status: Accepted

## Context

Speculative decoding lets a cheap drafter guess the next few tokens. The target model checks all the guesses in one pass, keeps the longest prefix that it agrees with, and adds one token of its own. The output stays the target model's own. At batch 1 a decode pass is bound by memory, so one pass that reads the weights once for several tokens can be faster.

Before milestone 8, the owner asked for an evaluation of the methods in Modular's inference handbook (inference-optimization/speculative-decoding): a separate draft model, Medusa, multi-token prediction (MTP), n-gram or prompt lookup, EAGLE 1 to 3, DFlash and DSpark, and adaptive draft lengths. The page does not discuss mixture-of-experts models. In such a model, each checked token can pick other experts. So a pass that checks k tokens reads more expert bytes than a pass of one token.

## Decision

1. Speculative decoding stays lever 2 of the speed roadmap. It starts after DeepSeek-V4-Flash runs end to end (milestone 9), not before milestone 8.
2. The drafters come from the target models' own checkpoints: the DSpark module of DeepSeek-V4-Flash-0731 and its MTP layer, and the drafter layers of the Inkling 2 models. No drafter is trained here.
3. Prompt lookup drafts tokens only after a long match. Drafts that are mostly wrong make decode slower.
4. When the lever starts, two parts come first:
   - A check pass for a few tokens that gives the same logits as the one-token pass, bit for bit. The prompt pass rounds its inputs to half (ADR-029), so it cannot check drafts.
   - A rollback of the KV cache and of the other per-token state for rejected drafts. For gpt-oss-20b that is a length counter. For V4-Flash the compressor and the indexer keep state too.

## Alternatives Considered

- Speculation on gpt-oss-20b now, with the published EAGLE-3 drafter for it (a 1.7 GB third-party file). gpt-oss-20b is the development model, not a target (ADR-037). The drafter also needs a model of its own in the engine.
- Medusa, separate draft models and DFlash. They need trained drafter weights that the target models do not ship.
- Prompt lookup now, because it needs no weights. On the 10 prompts of the greedy gate it gains little (see below), and its gain depends on the workload.

## Consequences

Two measurements on gpt-oss-20b, from files in the repository.

Distinct experts per layer for k consecutive decode tokens, from the four routing traces of ADR-012:

| Tokens checked in one pass | Distinct experts per layer | In units of one token's experts |
| --- | --- | --- |
| 1 | 4.0 | 1.0 |
| 2 | 6.1 | 1.5 |
| 4 | 9.0 | 2.25 |
| 5 | 10.1 | 2.5 |
| 8 | 12.5 | 3.1 |

Prompt lookup on the golden answers of the greedy gate (ADR-033) gives about 1.16 tokens per check pass. The matches had 2 to 4 tokens and the drafts 3 to 8. Those answers are mostly reasoning text, which does not repeat the prompt.

The estimates below assume that a pass costs its bytes at the speed of a one-token pass:

- With every expert in RAM, a pass of gpt-oss-20b reads 2.44 GB of fixed weights once and 1.27 GB of experts per token's worth. With 3 drafts it reads 5.3 GB and gives the accepted tokens plus one. At 80% acceptance that is about 2.1 times as fast as decode today, and at 60% about 1.5 times.
- Prompt lookup with 5 drafts at 1.16 tokens per pass is about 0.7 times as fast: slower than decode today.
- With experts streamed from the SSD, the extra experts of a pass are extra SSD reads. The gain falls to about the number of tokens per pass divided by the experts' cost from the table: about 1.3 times at best with gpt-oss-20b's overlap. DeepSeek-V4-Flash picks 6 of 256 experts per layer, and its overlap is not measured. It can be lower, and then the gain can be none.
- DeepSeek reports 60 to 85% faster generation per user on V4-Flash with DSpark than with one MTP layer. It measured on datacenter GPUs, where every expert is in GPU memory.
- So the lever helps most on Macs that hold the whole model in RAM, and least where the engine's claim lies: models larger than RAM. Milestone 9 measures V4-Flash's expert overlap first.
- [ADR-063](ADR-063-v4-dspark-acceptance.md) measured DSpark on V4-Flash: a check pass with 3 drafts gives 3.20 tokens. On a 24 GB Mac, the extra SSD reads make decode slower. On 48 GB or more, decode gets 1.2 to 1.5 times as fast.
