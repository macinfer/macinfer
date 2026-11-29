# ADR-016: Read the prompt in chunks, with the same bits as one token per pass

Date: 2026-11-16
Status: Accepted

## Context

The CPU runner read a prompt one token per pass. Each pass read every fixed weight: 1.27 GB of attention weights and 1.16 GB of output head. It also read the 4 experts of each layer for that token. With a 4 GB expert cache, most experts came from the SSD again for each token. On the M1 Pro, prefill ran at about 10.7 tokens/s, so a prompt of 1,024 tokens waited about 100 seconds for its first answer token.

The design document runs prefill in large chunks, "because each chunk costs one pass over the experts". The plan already had the pieces for it. Its activations say which buffers hold one row per token. `macinfer plan --chunk` sizes the memory of a chunk. The KV cache sizes its sliding-window rings for a chunk (ADR-004).

The CPU runner is the reference for the GPU runner. So a chunk must give the same logits as one token per pass, or every later comparison needs a tolerance.

## Decision

1. A pass runs every step of the plan on a group of tokens. Decode passes hold one token. A prompt goes in passes of up to `prefill_chunk` tokens: 512 by default, `--prefill-chunk` in `macinfer generate`, 1 for the old behavior.
2. New CPU kernels compute a product for several tokens at once. `matmul_bf16` loads each weight row once for up to 4 tokens, and `matmul_mxfp4` decodes each MXFP4 block once for up to 8 tokens. Each (row, token) value is summed in exactly the order of the one-token kernel, so the results are the same bits. The one-token calls now go through the same code.
3. At each router hand-off, the runner collects the experts that the pass's tokens chose in that layer, each once, in order of first use. For one token, that is the router's order, as before. One acquisition takes them all, so each expert is read at most once per pass, and computes all the tokens that chose it. A cache with fewer slots than that takes them in batches. Each token then sums its experts' outputs in its router's order.
4. Only the last token of a pass runs the final norm and the output head, because only its logits are needed.
5. Prefetch guesses run only in one-token passes, because the prefetcher guesses the experts of one token. The cache policy counts a pass as one token: each expert of a layer gets one use per pass, and the scores halve every 8 passes.

Tests:

- The batched kernels give each token the same bits as the one-token kernels. The tests use 1 to 9 tokens for BF16, and up to 11 tokens per expert for MXFP4.
- On the synthetic model, a 21-token prompt gives the same bits in chunks of 4, 21 and 32 as one token per pass. So do the decode steps after it. The prompt passes the sliding window of 8, so the KV ring wraps inside a chunk. With a tiny expert cache, a chunk takes its experts in batches, with the same bits.
- On the real gpt-oss-20b weights, 160 tokens of `p1024.txt` in passes of 100 and 60 give the last logits of one token per pass. The bits are the same.

Runs of `macinfer generate --cpu` on the M1 Pro used a 4 GB expert cache, low reasoning effort and greedy sampling. Each run started with a cold expert file. The old and the new binary alternated. `p1024.txt` gives 1,091 prompt tokens with the chat template, and `p32.txt` gives 99.

| Prompt | Version | Prefill tokens/s | First token after | Read from the SSD |
| --- | --- | --- | --- | --- |
| `p1024.txt`, 16 new tokens | One token per pass (before) | 10.9 and 10.6 | 100 and 103 s | 338 GB |
| | Passes of 128 tokens | 44.7, 45.7, 35.8 and 41.8 | 24 to 30 s | 74 GB |
| | Passes of 512 tokens (now) | 47.6, 42.6 and 43.9 | 23 to 26 s | 32 GB |
| `p32.txt`, 64 new tokens | One token per pass (before) | 9.7 and 10.5 | 10.2 and 9.4 s | 64 GB |
| | Passes of 512 tokens (now) | 40.4 and 34.4 | 2.5 and 2.9 s | 35 GB |

Decode stays the same. With profiles and 256 new tokens of `p32.txt`, the old binary decoded at 10.3 and 10.0 tokens/s and the new one at 10.1 and 10.4. All four runs took 69 to 70 ms of compute per token. The answers of all runs of one prompt are the same, byte for byte, for every chunk size. `bench/day_one.sh --quick` still gives the stored answer of the M1 Pro.

One run of `p1024.txt` per chunk size, new binary:

| Tokens per pass | 1 | 16 | 32 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prefill tokens/s | 10.8 | 29.0 | 35.6 | 44.6 | 44.7 | 45.2 | 47.6 |
| Read from the SSD | 337 GB | 150 GB | 117 GB | 90 GB | 74 GB | 48 GB | 32 GB |

From 64 tokens per pass on, the speed stays near 45 tokens/s while the reads keep falling. The CPU math is then the limit. In `bench_cpu_ops`, one layer of a 512-token chunk takes 0.47 ms per token for the experts, at 212 GMAC/s (billions of multiply-adds per second). Its BF16 products take 0.15 ms per token, at 176 GMAC/s. For 24 layers that is about 15 ms per token. The one-token kernels reach about 100 GMAC/s, because each decoded weight serves one token only.

The default is 512 tokens: it is as fast as 128 and reads less than half the bytes.

## Alternatives Considered

- A separate code path for prefill, so that decode keeps its own code. Two paths must then stay equal by hand. With one path, decode is the chunk of one token, and the tests compare the two.
- Kernels with another summation order, for example two sums per (row, token) so that two rows and four tokens fit in the registers. They can be faster, but the logits then differ from decode in the last bits, and every test needs a tolerance. Not tried.
- Prefetch of the next layer's experts during a chunk. The next layer's choice is known only after this layer's attention. A guess from this layer's hidden state, as in decode, can start the reads earlier. Not tried yet.

## Consequences

- A long prompt reaches its first answer token about 4 times sooner on the M1 Pro: 23 to 26 seconds instead of 100 for `p1024.txt`, with a tenth of the SSD bytes.
- A pass of 512 tokens needs about 180 MB of buffers, where a pass of one token needed less than 1 MB. The sliding-window rings of the KV cache grow from 255 to 639 rows.
- The cache policy sees one use per expert per pass in a prompt, so decode starts with other experts in RAM than before. Decode speed stayed within the spread of the runs.
- The replay of routing traces (ADR-012) still reads prompt tokens one at a time. For prompt tokens, its reads no longer match a run. For decode tokens, nothing changes.
- The GPU runner runs the same plan per pass, so its kernels need a token dimension too. The CPU runner gives their reference, with the same bits as one token per pass.
- The SSD now takes about 6 of the 23 seconds of `p1024.txt`. Reads of the next layer's experts during a chunk, and faster attention for long prompts, are the next candidates.
