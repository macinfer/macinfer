# ADR-031: The GPU runner reads a prompt in passes on TensorOps

Date: 2026-11-21
Status: Accepted

## Context

The GPU runner read a prompt token by token, at about 64 tokens/s for gpt-oss-20b on the M5 Pro with every expert in RAM. The CPU runner already reads a prompt in passes of up to 512 tokens (ADR-016). Milestone 7 has the kernels for such a pass on the GPU: TensorOps matmuls with half inputs and a bias in the tile (ADR-028, ADR-029), and the grouping of a pass's tokens by expert (ADR-030).

## Decision

1. A call with several tokens goes in passes of up to `prefill_chunk` tokens, 512 by default (`generate --prefill-chunk`). A pass walks the same plan as a decode pass. Most steps run the same kernels with the pass's token count.
2. Three kinds of step differ in a prompt pass:
   - The BF16 products run `matmul_bf16`. Each activation that such a product reads gets a half copy once, after the step that writes it.
   - At each hand-off, the CPU groups the pass's tokens by expert and gets every expert that the pass picked, in one acquisition. The next segment runs one matmul per expert.
   - The output head reads only the last token's row.
3. The CPU encodes a segment only after the hand-off before it, because the expert dispatches depend on that hand-off's groups. So a prompt pass has no gates, and its parameter arena resets after each segment.
4. A prompt pass prefetches nothing. The cache policy counts a pass as one token, as in the CPU runner.
5. The runner reads a prompt token by token in three cases: the GPU has no Metal 4 support, the prefill kernels do not build, or the cache cannot hold one layer's experts and one step more. `prefill_chunk = 1` forces this path, which every Mac from the M1 Pro on keeps (ADR-010).
6. The activation buffers hold one row per token of the longest pass. The trace writes one line for each token of a pass.

## Alternatives Considered

- Encode the next segment ahead behind a gate (ADR-021). The expert dispatches of a segment depend on the groups of the hand-off before it, so they are known only then. An indirect dispatch can lift that, later.
- Take the experts in batches, as the CPU runner does. If the cache cannot hold a layer's experts, that still allows a prompt pass. It needs several command buffers per segment. It is later work, and DeepSeek-V4-Flash with a small cache will need it.
- Convert each product's input to half on its own. q, k and v read the same input, so that converts it three times.

## Consequences

`macinfer generate` on the M5 Pro, gpt-oss-20b, Xcode 27.3 beta 2, on battery power, prompt speed:

| Prompt | Expert cache | Token by token | In passes |
| --- | --- | --- | --- |
| `p32.txt`, 99 tokens | All experts | 66 tokens/s, 1.50 s | 678 tokens/s, 0.15 s |
| `p1024.txt`, 1,091 tokens | All experts | 63 tokens/s, 17.3 s | 942 tokens/s, 1.16 s |
| `p32.txt` | 2 GB | 15 tokens/s, 6.5 s | 117 tokens/s, 0.85 s |
| `p1024.txt` | 2 GB | not run | 356 tokens/s, 3.1 s |

- The greedy answer of `p32.txt` is still the golden one, 7c2dc7d7, byte for byte. Decode speed does not change.
- A new gate reads 100 tokens of the transformers fixture in passes of 64, then 60 tokens one by one. The last prompt token reaches a cosine similarity of 0.99999996. The routers' near ties set the worst case. With half inputs, a few tokens use another expert in a few layers. Token 115 did so in four layers and reached 0.99903, and the top token stayed the same. So the gate asks 0.998 and the same top token of every token. At most one token in ten, or one token in a short run, can stay below 0.99999. 58 of 61 tokens reach 0.99999.
- The one-token path keeps its gates: the whole-model check against transformers, and the streaming gate, bit for bit.
- New tests on the synthetic model check the following. A prompt in passes stays close to the one-token path. A smaller cache gives the same bits in a prompt pass. A cache that is too small reads the prompt token by token.
- With passes of 512 tokens, the buffers of gpt-oss-20b take about 170 MB more.
- Nothing here ran on an M1-class GPU. On such a GPU, the run-time check decides between the two paths.
