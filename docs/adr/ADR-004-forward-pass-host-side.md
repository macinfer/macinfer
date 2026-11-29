# ADR-004: The host side of the gpt-oss forward pass

Date: 2026-11-15
Status: Proposed. When the kernels are written, they can change the buffer types and the step list.

## Context

The Metal kernels wait for Xcode. The host side of the forward pass does not: the order of the steps, the KV cache, the RoPE tables and the buffers between the kernels. These parts also fix the interface that the kernels must implement, so they are decided here.

The math comes from transformers' gpt-oss code (`modeling_gpt_oss.py`):

- RoPE rotates the first half of each head against the second half. YaRN sets the frequencies and multiplies cos and sin by 0.1 ln(32) + 1 = 1.3466.
- In a sliding-window layer, query q sees key k if k > q - 128. So the window holds the query itself and the 127 positions before it.
- Each head has a learned sink logit. The softmax runs over the visible keys and the sink, and then the sink is dropped.
- The router keeps the top 4 of 32 logits and takes a softmax over those 4.
- The expert's gate_up output interleaves gate (even entries) and up (odd entries). The activation is gate * sigmoid(1.702 gate) * (up + 1), with gate clamped above at 7 and up clamped to [-7, 7].

`macinfer plan models/gpt-oss-20b` gives these numbers for one decode token, from the real tensor headers:

| Part | GB per token | Share |
| --- | --- | --- |
| Attention projections (q, k, v, o) and sinks | 1.274 | 34% |
| Output head (`lm_head`) | 1.158 | 31% |
| Experts, gate_up and down | 1.271 | 34% |
| Routers, norms, embedding row | 0.005 | under 1% |
| KV cache reads at position 8,192 | 0.204 | in addition |
| KV cache reads at position 131,072 | 3.224 | in addition |

## Decision

1. The forward pass is data first. `decode_plan()` lists every kernel step of one token: its weights and their bytes, its input and output buffers, and the attention window. The runner will walk this list and encode one kernel per step. A test checks that every buffer is written before a step reads it, and that the bytes equal `decode_byte_budget()`.
2. The GPU work splits at each router. A segment holds the expert block of layer L, then the attention block and router of layer L + 1, as the design document says. 24 layers make 25 segments, each one command buffer, each followed by a hand-off: 24 router choices for the CPU, then the logits.
3. Activations between kernels are float32. At one token they are a few kilobytes, so their precision costs no bandwidth. A pass of 512 tokens needs 114 MB of them.
4. The KV cache has one buffer per layer: keys `[capacity][kv_heads][head_dim]`, then values in the same shape. Position p is in row p mod capacity in every layer. A full layer holds the whole context. A sliding layer holds window - 1 + max_chunk rows, 639 for chunks of 512. The proposed type is BF16, the type of the reference model.
5. The host computes the RoPE frequencies once. Each one is the correctly rounded float32 value, which is at most 1 ulp from transformers' value. The kernel computes cos and sin for each position in float32.
6. An optional step runs the next layer's router on the current hidden state, for prefetch. It adds 0.1% of the bytes.

## Alternatives Considered

- Write the runner first, with the plan only in the code. The runner cannot run before the kernels, so no test of it is possible today. As data, the plan is tested today, and `macinfer plan` shows where the time of one token goes.
- One command buffer per token, with the expert choice made on the GPU. This removes the 24 hand-offs, but the CPU must map experts to slots while some experts still stream from the SSD. This is the "fast path" lever of the speed roadmap and comes after milestone 7.
- A sliding layer with a full-length cache. This is simpler, but it uses 12 × 131,072 × 2 KB = 3.2 GB more at the longest context.
- A precomputed cos and sin table for every position. This is 131,072 × 32 × 2 × 4 bytes = 33.5 MB for work that the kernel does in a few instructions.
- BF16 activations, as transformers uses. These are closer to the reference rounding but less precise, and at one token they save nothing.

## Consequences

- The kernels must read and write float32 activations and the KV layout above. A kernel that fuses steps (for example q, k and v in one matvec) replaces those steps in the plan.
- The output head reads 1.16 GB per token, 31% of the weight bytes. Its matvec is as important as all the attention projections together.
- At long context the KV cache reads grow to the size of the weights: at 131,072 tokens decode reads 6.9 GB per token instead of 3.7 GB. The attention kernel needs the same bandwidth care as the matvecs.
- An ADR after the first kernels must decide the KV type (BF16 or F16) and whether decision 3 stays.
