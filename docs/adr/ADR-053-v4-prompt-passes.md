# ADR-053: The V4 runner reads prompts in passes

Date: 2026-11-23
Status: Accepted

## Context

The DeepSeek-V4 GPU runner read a prompt token by token, at about 6.5 tokens/s on the M5 Pro with an 8 GB expert cache. Each token reads its experts from the SSD, so a prompt of 64 tokens read 125 GB, and one of 512 tokens 929 GB. A 2,048-token prompt took more than 5 minutes.

In a pass of many tokens, each expert that any token picks is read once for all of them. The gpt-oss runners read prompts in passes since milestone 7 (ADR-016, ADR-028 to ADR-031). The V4 decode kernels compute one token. The CPU reference of milestone 8 already runs passes of any size, so it can check a GPU pass.

## Decision

1. `GpuRunner::prompt()` reads a prompt in passes of up to `GpuRunnerOptions::prompt_pass_tokens` tokens, 2,048 by default. A piece of fewer than `kMinPassTokens` (16) tokens goes token by token. The pass buffers take room from the automatic expert cache: about 0.4 MB per token, plus about 0.6 GB that does not grow with the pass.
2. New kernels for passes. `kernels/v4_matmul.h` multiplies on TensorOps (`matmul2d`):
   - `matmul_fp8` takes the FP8 projections. Its block scales cannot be V4's one scale per 128 x 128 values: `tensor_blockwise` accepts only the MX kind, one scale per 32 values of a row. So the kernel multiplies the bare E4M3 codes in blocks of 128 along K. It adds each block's sum times its tile's scale, as DeepSeek's FP8 GEMM does. A second `matmul2d` in `multiply_accumulate` mode adds the low half of a float input.
   - `matmul_bf16_f32` takes the router and the compressors, with float inputs as in decode.
   - `v4_matmul_mxfp4` takes the routed experts, with strides so that w1 and w3 write the halves of one row.
   - `split_half` writes the input of the grouped `wo_a`, which the reference does not round to FP8, as two halves that hold about 22 bits.
3. `kernels/v4_prompt.h` extends the attention and expert steps of decode to the tokens of a pass:
   - `compressor_pass_emit` makes every entry that a pass completes in parallel, from the pass's rows and the state before it. `compressor_pass_state` then leaves the same state as the tokens one by one.
   - `indexer_pass_scores` and `top_k_pass`: each token sees the entries whose chunks end before it. `top_k` and `top_k_pass` share one select function.
   - `v4_attention_pass` reads the window from the ring for positions before the pass and from the pass's own kv after. `v4_ring_store` then writes the pass's last rows into the ring. All heads of a token share its keys. So one threadgroup takes up to 64 heads, two per SIMD group, and loads each key into threadgroup memory once for all of them. The steps of 64 keys and the order of every sum stay those of the decode kernel.
   - `v4_expert_accumulate` adds a chunk's expert outputs into each token's running sum. The chunks run in order of expert id, so every sum adds in the order of the decode path.
   - `rope_pairs` takes a position per group of rows.
4. A pass runs each layer as one attention command buffer for all its tokens, then a hand-off.
   - The attention's own steps run in sub-batches of 512 tokens (`kPassSubTokens`): wq_b, the indexer's query and top-k, the attention, wo_a and wo_b. So their buffers do not grow with the pass.
   - The CPU groups the tokens by expert and loads the layer's experts in chunks. A chunk holds at most a third of the cache's free slots. It also holds at most 8,192 rows of (token, expert) choices (`kPassExpertRows`), the size of the experts' scratch.
   - Each chunk's command buffer is encoded as soon as `begin_acquire()` picked its slots, and waits at a gate while the SSD reads its experts (ADR-051). When the reads end and the chunk before is done, the CPU opens the gate. During the reads, the empty kernels of ADR-051 keep the GPU awake. The GPU runs each chunk while the SSD reads the next.
   - A chunk's `begin_acquire()` keeps the layer's other guesses (`cancel_guesses` false), because they are for the later chunks.
5. At the end of each hand-off, the pass starts the reads of the next layer's likely experts: every token's top guesses of the next router on this layer's input, or the rows of `tid2eid` for a hash layer. They load while the GPU runs the next layer's attention.
6. `bench_v4_decode` reads its prompt through `prompt()`, from the 2,310 tokens of `layers.safetensors`. The first 304 are the tokens of `model.safetensors`, so a 64-token prompt does not change. `--prompt-pass` sets the pass size, `--tokens 0` stops after the prompt, and a `PassProfile` splits the pass's time.

## Alternatives Considered

- Passes without the reads of the next layer. A 2,048-token pass took 24.8 s instead of 13.2 s: 9.5 s of attention on the GPU while the SSD was idle, then 9.6 s of expert waits while the GPU was idle.
- A plane of expanded scales, one per 32 values of a row, for the MX block scales of `matmul2d`. It works, but it adds a byte per 32 weights of every FP8 matrix, about 180 MB. The products block by block need no extra memory.
- Half inputs for `wo_a`. Half holds 11 bits of a float. `split_half` keeps almost all of them for twice the work of one small product.
- All of a layer's experts in one acquisition, as the gpt-oss prompt pass does. A V4 layer has 256 experts of 13.4 MB, and the cache of a 16 GB Mac holds fewer. Chunks work with any cache.
- One threadgroup per token and head for the attention, as decode does. Every head then reads the token's keys again. In a 2,048-token pass this kernel took 9.6 s of GPU time. With 32 heads per threadgroup it took 4.3 s, and with 64 heads, two per SIMD group, 3.1 s. The kernel times come from runs with `--kernel-times`, whose timestamps slow each kernel.
- All of a pass's buffers in rows per token, the first version. Its buffers took 1.1 MB per token, 2.2 GB for 2,048 tokens, so the default pass held 1,024 tokens. A 2,048-token prompt then took two passes and 19.1 s, against 13.2 s in one.
- An experts' scratch of 4,096 rows. It takes 0.22 GB less, but a 2,048-token pass read 145 GB instead of 139 GB: smaller chunks leave less room for the next layer's guesses. A scratch of 12,288 rows read 138 GB, no less than 8,192.
- Expert chunks that the CPU submits after their reads, without a gate. While the SSD reads a chunk, the GPU idles and powers down. When the chunks ran one after another in a 1,024-token pass, they took 2.9 s in all to start, about 27 ms each. The pass took 12 to 13 s instead of 10. The first version let chunks overlap, which hid most of this delay, but the running sum needs them in order.
- A faster attention kernel on the matrix units, as the gpt-oss prompt attention does (ADR-036). A 2,048-token pass now spends 5.3 s in its attention command buffers, but the SSD reads take as long. It matters for prompts longer than 2,048 tokens. Not done yet.

## Consequences

The runs used the M5 Pro on the adapter on 2026-11-23, with Xcode 27.3 beta 2, the release build and an 8 GB expert cache. The prompt starts with an empty cache. The passes are those of the final version, with passes of up to 2,048 tokens. The prompts of 8 tokens go token by token (`kMinPassTokens`), so their pass time comes from the first version:

| Prompt | Token by token | One pass | SSD reads token by token | SSD reads in a pass | Pass faster by |
| --- | --- | --- | --- | --- | --- |
| 8 tokens | 1.9 to 2.4 s | 2.7 s | 21.8 GB | 22.6 GB | 0.7 to 0.9 times |
| 16 tokens | 3.3 s | 2.9 s | 38.2 GB | 33.1 GB | 1.1 times |
| 32 tokens | 5.6 s | 3.9 s | 65.9 GB | 46.4 GB | 1.5 times |
| 64 tokens | 10.7 s | 5.1 s | 125.1 GB | 63.3 GB | 2.1 times |
| 128 tokens | 19.1 s | 6.6 s | 220.1 GB | 82.2 GB | 2.9 times |
| 256 tokens | 38.4 s | 7.7 s | 448.2 GB | 103.3 GB | 5.0 times |
| 512 tokens | 79.3 s | 8.9 s | 928.5 GB | 118.5 GB | 9.0 times |
| 1,024 tokens | 162.8 s | 9.9 s | 1,963.7 GB | 131.1 GB | 16 times |
| 2,048 tokens | about 325 s, from 6.3 tokens/s | 10.4 s | | 138.5 GB | about 31 times |

- From 16 tokens on, a pass is faster than token by token, and at 8 tokens token by token is faster: hence `kMinPassTokens`.
- A pass of 64 tokens reads half the bytes of token by token, one of 512 tokens 13%, and one of 1,024 tokens 7%. A long pass reads most of the experts once: 138.5 GB for 2,048 tokens, close to the 147 GB of all experts.
- A 2,048-token pass runs at about 13 GB/s from the SSD, so the SSD sets its speed. Its attention command buffers take 5.3 s on the GPU and run while the experts load.
- The buffers of a 2,048-token pass take 1.44 to 1.47 GB: about 0.8 GB in rows per token, 0.43 GB for the experts' scratch and 0.18 GB for the attention's sub-batches.
- Small model: a 30-token pass gives logits within 2.6e-7 of the CPU model, which runs the same pass, and decode gives 3.5e-7 (`DeepseekV4Gpu.PromptPassMatchesTheCpuModel`). Passes of 17, 1 and 18 tokens give 2.0e-7. So does a 30-token pass in 4 attention sub-batches with an experts' scratch of 32 rows. Each pass kernel gives every token the same bits as the decode kernel (`V4Prompt` tests), except the products, which add in another order.
- Real weights: the 301-token prompt of the ADR-045 fixture in one pass takes 7.7 s with a 4 GB cache. Its logits at position 300 have a cosine of 1 - 2.6e-3 with DeepSeek's reference. The top token is 16, and the reference's is 14 with a gap of 0.019, a near tie that ADR-045 allows. Positions 301 to 303, decoded after the pass, get the reference's top tokens.
- After a pass, greedy decode can take another path than after the same prompt token by token. For the bench's 64-token prompt, the first 13 generated tokens are the same, then a near tie flips. ADR-045 found that this model's FP8 roundings amplify float32 noise. Both paths stay within the limits of ADR-045.
- The pass buffers take 1.44 GB from the automatic cache: 575 slots instead of 681. With the same generated tokens, decode takes 142 ms per token instead of 137 to 138 ms, about 3 to 4% slower. `prompt_pass_tokens = 1` keeps the old cache.
- The decode numbers of `bench_v4_decode` before this ADR came after a prompt read token by token. `--prompt-pass 1` gives that again.
- The M1 Pro was not measured. Its smaller cache gives smaller chunks, and the TensorOps kernels must build on it.
