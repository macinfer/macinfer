# ADR-030: A prefill pass groups each layer's tokens by expert

Date: 2026-11-21
Status: Accepted

## Context

In a prefill pass of T tokens, the router of each layer picks k experts per token. The TensorOps matmuls (ADR-028, ADR-029) multiply one weight matrix with many rows at once. So each expert must find the rows of its tokens next to each other. Each token must then find its k expert outputs again for the weighted sum.

The CPU runner groups a pass's experts in the order of first use. If the cache is too small for all of them, it takes them in batches (ADR-016). On the GPU, the grouping also decides where each row lives in memory.

## Decision

1. The CPU groups the pass's choices at the hand-off, with `experts::group_tokens()`. It reads the router's ids there anyway, to get the experts from the expert store. The groups follow the expert ids, and the rows of a group follow the tokens. A row map gives the grouped row of each choice.
2. `gather_half` copies each token's normed row once for each of its k choices, as half, into the grouped order.
3. `matmul_mxfp4` runs once per expert that the pass picked: for gate_up, then for down, each on its group's rows. `swiglu` and `to_half` run on all rows between the two.
4. `expert_combine` adds each token's k outputs in the router's order through the row map. So the order of the groups changes no bit of the result.

## Alternatives Considered

- Group on the GPU. It needs a sort or a prefix sum on the GPU, and the CPU reads the ids anyway for the expert store.
- One dispatch for all experts, with the expert as a third grid dimension. gpt-oss-20b has at most 32 experts per layer, so the dispatches stay few. For DeepSeek-V4-Flash with 256 experts per layer, one dispatch can pay off.
- Copy the down outputs back to the token order and use `expert_sum`. That copies T x k x hidden floats once more.
- One kernel for SwiGLU and the rounding to half. It saves a pass, a fusion for later.

## Consequences

- New tests check the grouping on the CPU, and the whole expert block on the GPU against the CPU's decode-path math. The GPU block stays within two half steps of each SwiGLU output. With the row map left out, the block test fails.
- A pass needs buffers for T x k rows. For gpt-oss-20b at 512 tokens that is 2,048 rows, about 120 MB in all.
- Nothing measures the speed of the block yet. Step 5 of milestone 7 measures the whole prefill.
