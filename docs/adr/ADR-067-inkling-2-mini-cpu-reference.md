# ADR-067: The Inkling-2-Mini CPU reference matches transformers

Date: 2026-11-25
Status: Accepted

## Context

Milestone 10 ports Inkling-2-Mini as milestone 8 ported DeepSeek-V4: a CPU reference first, checked against reference code, then the repack and the GPU runner (ADR-066). The reference code is the `inkling2_loop` port of transformers v5.24.1. On 2026-11-25 the owner approved the download and the plan, and asked for code first and ADRs after it.

## Decision

1. `tools/fixtures/make_inkling2_fixtures.py` writes a small checkpoint with the names and formats of the release: 8 layers, hidden size 64, NVFP4 experts in layers 0 to 5 and MXFP8 experts in layers 6 and 7. transformers loads it with its own conversion rules, and runs it in float32 on the CPU. So the C++ loader and transformers read the same file. The output files go to `tests/fixtures/inkling2/`, 2.3 MB in all.
2. The small model has every layer kind of the release: window and global attention, inside and outside the loop, and in the second and third passes with messages. Its window, its relative extent and its log-scaling floor are shorter than its 20-token prompt, so the tests cover each of these limits.
3. The CPU reference in `src/model/inkling2/` has these parts:
   - `config`: the release's `config.json`, with its own key names.
   - `linear`: the BF16, NVFP4 and MXFP8 products. A weight is decoded as transformers decodes it: code times scale, then times the expert's factor, in float32.
   - `ops`: the norms, the length limits, the short convolutions with their state, the block residuals and the message gates.
   - `attention`, `moe` and `layer`: the attention of both kinds, the routing and experts, and one decoder layer.
   - `weights`: the loader of a layer and of the weights outside the layers, copied or mapped.
   - `model`: the whole model with the three loop passes. Each layer run keeps its own state, 48 runs for 24 layers.
4. Every layer run keeps the keys and values of all positions. The window layers attend to the last 1,024 of them. A later step decides how the GPU runner stores them.
5. The tensor lookup, the file maps and the tensor reader moved from `deepseek_v4/weights` to `model/tensor_store`, so that both models share them. The DeepSeek-V4 loader keeps its own getters for its matrix formats.
6. The real-layer gate runs layers 1, 5, 7, 11, 20 and 23 of the release, one at a time. A deep layer's real inputs depend on every layer before it. So the gate builds each layer's inputs from the normed embeddings of 1,304 tokens of `docs/design.md`. The reference runs the tokens in one pass. The port runs a prompt pass of 1,300 tokens and 4 decode steps.

## Alternatives Considered

- Copy the reference's code into the fixture script, as the V4 script patches DeepSeek's kernels. transformers runs on the CPU as it is, so the script imports it without changes.
- Store the real inputs of each layer, from a run of the whole model. For 1,304 tokens, a loop layer with its blocks and messages needs about 80 MB of inputs. The built inputs need none.
- One limit for the whole model at the layer limit of 1e-5. float32 noise grows over 16 layer runs: see the table.

## Consequences

Measured on 2026-11-25 on the M5 Pro with Xcode 27.3 beta 2, transformers 5.24.1 and torch 2.15.0:

| Part | Fixture | Difference from the reference |
| --- | --- | --- |
| NVFP4 and MXFP8 decode | every code byte, E4M3 scales with subnormals and 448, E8M0 scales from 2^-127 | none, bit for bit |
| Each of the 16 layer runs: queries, keys, values, attention, expert input, router, experts, output | a 20-token prompt pass, then 5 decode steps | at most 1e-5 |
| The whole small model: the last block mix and the logits | the same run | 4.9e-5 and 7.9e-5 |

For a layer, the differences are relative to 1 + |reference value|. For the whole model, they are relative to 1 + the largest value of a row.

- We moved the reference's embeddings by float32 noise (`--noise`). Then it moved from itself by up to 6.6e-5 in the last block mix and 1.15e-4 in the logits. The whole-model limit is 1.5e-4.
- On the small model the experts of each token are the same as the reference's in every layer run.

The real-layer gate, release build, over 1,304 tokens with the results at 21 positions. "Reference against itself" is the reference with its input moved by float32 noise (`--real --noise`):

| Layer | Kind | Port: lowest cosine, largest row error | Reference against itself |
| --- | --- | --- | --- |
| 1 | window, NVFP4 | 1 - 1.5e-12, 1.4e-6 | 1 - 4.0e-13, 8.0e-7 |
| 5 | global, NVFP4 | 1 - 3.3e-12, 2.4e-6 | 1 - 2.2e-12, 1.9e-6 |
| 7 | window, loop with messages | 1 - 4.6e-12, 1.8e-6 | 1 - 1.7e-12, 1.2e-6 |
| 11 | global, loop with messages | 1 - 5.2e-12, 3.9e-6 | 1 - 3.1e-12, 3.8e-6 |
| 20 | window, MXFP8 | 1 - 1.9e-12, 1.3e-6 | 1 - 6.3e-13, 8.7e-7 |
| 23 | global, MXFP8 | 1 - 1.6e-12, 1.4e-6 | 1 - 1.3e-12, 1.0e-6 |

Each row gives the worst of the attention output, the expert input, the expert output and the layer output.

- The port differs from the reference by about the reference's own float32 noise. The model rounds no input, so a small difference stays small. The gate's limits are 1 - 5e-11 in cosine and 4e-5 in row error, about 10 times the noise.
- In all six layers, every kept position chose the same 8 experts as the reference.
- The reference run takes 16 s and 12.9 GB, because transformers decodes a layer's experts to float32. The port takes about 1.7 s per layer in the release build.
- The fixture of the real layers takes 4.7 MB in Git LFS.
- Next: the repack, with two record sizes (ADR-066), then the GPU runner. Its kernels need the owner's approval. The tokenizer uses the split rule of gpt-oss's o200k tokenizer.
