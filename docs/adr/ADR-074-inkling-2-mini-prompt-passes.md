# ADR-074: The Inkling-2-Mini runner reads prompts in passes

Date: 2026-11-28
Status: Accepted

## Context

The Inkling-2-Mini GPU runner read a prompt one token at a time: 49 command buffers and all 48 layer runs per token. On the M5 Pro with a fixed 8 GB expert cache, it read about 17 to 19 tokens/s. A prompt of 1,024 tokens took 59.3 s before the first answer token, and it read 364 GB from the SSD. Long prompts come from pasted files, long system prompts and requests through `serve`.

In a pass, each layer run computes all tokens of the prompt at once. The GPU reads each weight once for all tokens, and the matrix units do the products. Each expert that any token picks comes from the SSD once for the whole pass. The DeepSeek-V4 runner reads prompts in passes since ADR-053. The Inkling CPU reference runs passes of any length, so it can check a GPU pass.

On 2026-11-27 the owner approved three decisions of the plan: the new kernels, half inputs for the large products, and pass buffers that the expert cache lends.

## Decision

1. `GpuRunner::prompt()` reads a prompt in passes of up to `GpuRunnerOptions::prompt_pass_tokens` tokens, 2,048 by default. A piece of fewer than `kMinPromptTokens` (4) tokens goes token by token. `chat` and `generate` take `--prefill-chunk`, and 1 reads token by token. In the runner's code a "pass" without "prompt" is a pass of the loop, so the names of this ADR say "prompt".
2. New kernels, all Inkling's own:
   - `kernels/inkling2_matmul.h`: BF16 products on half inputs and on float inputs, and the expert products on token groups. The MXFP8 experts go into `matmul2d` as stored. `matmul2d` takes no E4M3 scale per 16 values. So the NVFP4 kernel decodes each step of 64 inputs of its 128 rows into threadgroup memory as half. The decode is exact (ADR-066).
   - `kernels/inkling2_prompt.h`: the copies to half and the gather of an expert group's rows. It also has the pass versions of the block mix, the convolutions, the length limits, the attention, the store of keys and values, the router and the sum of the expert outputs.
3. The large products take half inputs: the queries, keys, values, output gate, output projection and experts. The small products take float inputs, as in decode: the router and its guess, the sinks, the relative states, the convolution taps and the message gates. `GpuRunnerOptions::prompt_float_inputs` runs every product on float inputs, the experts with the matrix-vector kernels of decode. The tests use it to check the pass against the CPU reference.
4. A pass runs each layer run as one attention command buffer for all its tokens, then a hand-off, as in ADR-053:
   - The attention command buffer first ends the run before: the convolution of its experts' sums and the new running sums. Then it runs the first half of the run, up to the router and the guess of the next run's experts.
   - The CPU groups the tokens by expert and loads the run's experts in chunks. A chunk holds at most a third of the cache's free slots. Each chunk's command buffer waits at a gate while the SSD reads its experts, and runs while the SSD reads the next chunk.
   - At the end of the hand-off, the reads of the next run's likely experts start: the 6 best guesses of every token.
5. The pass's buffers live in slots that `prompt()` borrows from the expert cache with the shared `ExpertStore::lend()`, as ADR-054 does for DeepSeek-V4. A pool block holds at least the buffers of the longest pass, because a loan lies in one block. The experts' scratch holds at least the pass's tokens, because one expert group can hold a row for each token.
6. The block sums of a pass keep all tokens of a block next to each other. The CPU counts the most blocks and message sources that a token holds at a time: 4 and 2 for Inkling-2-Mini.
7. `bench_inkling2_decode` takes `--prompt-pass`, `--prompt-min` and `--prompt-float`, and it prints where a pass's time went.

## Alternatives Considered

- Float inputs for every product. On the real weights the pass then matches decode to a cosine of 1 - 1.2e-12. But a prompt of 1,024 tokens took 7.35 s instead of 2.26 s: the expert products run on the matrix-vector kernels of decode. Expert products on float inputs on the matrix units are not built.
- Expert products in two halves of each float input, as the grouped `wo_a` of DeepSeek-V4 (ADR-053). They keep about 22 bits for twice the work of the largest products. Not tried.
- The attention on the matrix units, as ADR-036 and ADR-039 did for gpt-oss. The attention command buffers take 1.34 s of a 1,024-token pass and 1.97 s of a 1,304-token pass, so they are the next lever.
- The limit of DeepSeek-V4, 16 tokens. Inkling's passes are faster from 4 tokens on (below).
- Sub-batches for the attention's temporaries, as in ADR-053. A 1,024-token pass borrows 0.58 GB and a 1,304-token pass 0.67 GB, so the buffers fit without them.
- Buffers made at load. The cache is then smaller all the time, and decode with a smaller cache is slower.

## Consequences

The runs used the M5 Pro on 2026-11-28, with Xcode 27.3 beta 2 and the release build. `bench_inkling2_decode` read the first tokens of `tests/data/inkling-2-mini/layers.safetensors` with a fixed 8 GB cache that started empty, unless a line says otherwise.

| Prompt | Token by token | One pass, half inputs | One pass, float inputs | Pass faster by |
| --- | --- | --- | --- | --- |
| 2 tokens | 0.19 s | 0.28 s | | 0.7 times |
| 4 tokens | 0.32 s | 0.28 s | | 1.1 times |
| 8 tokens | 0.54 s | 0.39 s | | 1.4 times |
| 16 tokens | 1.05 s | 0.55 s | | 1.9 times |
| 64 tokens | 3.55 s | 0.95 s | 1.06 s | 3.7 times |
| 256 tokens | 13.13 s | 1.78 s | 1.99 s | 7.4 times |
| 1,024 tokens | 59.27 s | 2.26 s | 7.35 s | 26 times |
| 1,304 tokens | | 3.63 s | | |

- A pass of 1,024 tokens read 27.7 GB from the SSD instead of 364 GB. Its attention command buffers took 1.34 s on the GPU and its expert chunks 0.59 s.
- With the default automatic cache and the memory watch, a 1,304-token prompt took 5.31 s. macOS was short of memory, and the watch gave 2 blocks back during the decode after it.
- Small model, against the CPU reference: with float inputs, a first pass of 20 tokens, 5 decode steps and a second pass of 25 tokens stay within 4.7e-6 to 2.0e-5. Decode alone stays within 3.4e-5. With half inputs the logits differ by up to 0.56 of a row's largest value. Half rounding upstream of a router tips the small model's near ties of random weights, also with only the attention products in half. Many chunks give the same bits as one chunk.
- Real weights, a 64-token prompt in one pass against the same tokens one by one: with float inputs, a cosine of 1 - 1.2e-12 and a largest row error of 9.5e-7. With half inputs, a cosine of 1 - 1.21e-3 and a largest row error of 2.6e-2. Both kept the top token and the 4 greedy tokens after it.
- Each kernel has a test on random data. The block mix, the length limits and the router give the same bits as the decode kernels run token by token. The static convolution differs from decode in the last bit: with fast math, the compiler fuses the products of two kernels in other ways. The convolution states are the same bits.
- The chunk test found a bug in the first version: the experts' scratch was smaller than one expert group, and a chunk wrote past it.
- Decode keeps its speed. The test used a fixed 6 GB cache and read the prompt token by token. Five rounds in turns took a median of 58.66 ms per token after this ADR and 58.32 ms before, with the same tokens. The decode path did not change, and the gap follows the GPU's busy time, which moves by up to 0.6 ms between identical runs.
- The M1 Pro was not measured. Its smaller cache gives shorter passes and smaller chunks.
- Next: the attention on the matrix units, then `serve`, which sends long prompts.
