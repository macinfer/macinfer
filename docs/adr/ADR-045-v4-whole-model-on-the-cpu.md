# ADR-045: The whole DeepSeek-V4 model runs on the CPU from the mapped checkpoint

Date: 2026-11-22
Status: Accepted

## Context

The CPU reference of DeepSeek-V4-Flash passes the one-layer gate (ADR-044). The next step is the whole model: the embedding, all 43 layers and the output head. Its weights take 155 GB, and the development Mac has 24 GB of RAM. The loader of ADR-044 copies one layer into memory, 3.6 GB.

## Decision

1. The `Model` class in `src/model/deepseek_v4/model.hpp` runs a pass as `Transformer.forward` of DeepSeek's reference code does. It copies each token's embedding row into the 4 streams and runs the 43 decoder layers. Then it mixes the last token's streams with `hc_head`, applies the norm and multiplies by the BF16 output head. It returns the logits of the last token, as the reference does.
2. The loader can map the checkpoint files into memory (`FileMaps`, with `MappedFile` in `core/file_io.hpp`). Then the FP8 and FP4 codes, their scales and the BF16 head stay in the mapped files. The OS file cache reads them from the SSD at the first access of a product. The loader still decodes the small BF16 tensors and copies the F32 and I64 tensors. A float or an int64 must start at a multiple of its size, and these tensors can sit at other offsets. All 43 layers and the head then hold 1.58 GB.
3. The model tells the OS which mapped bytes it reads next (`madvise` with `MADV_WILLNEED`). While a layer computes, the OS reads the next layer's FP8 matrices. If the tokens of a pass pick at least as many experts as there are, it also reads all routed experts of the next layer. A smaller pass announces only the experts that it picks, after the routing.
4. The FP8 and FP4 decode loops of the linear layers decode the E8M0 scale once per tile or group of values, not once per value. FP4 decodes through a table of the two values of each byte. The decoded values are the same.
5. With `--model`, the fixture script runs DeepSeek's reference over the whole model, with one layer's weights in memory at a time. For each decode step, it loads the weights of each layer again, while the layers keep their caches. The run reads a prompt of 301 tokens of real text, then 3 decode steps.
6. The test of the whole model asks for the logits within a cosine similarity of 1 - 5e-2 of the reference. It also asks for the same top token, unless the reference rates the port's top token within 1.0 of its own top logit. A debug build skips the test.

## Alternatives Considered

- Copy one layer at a time, as the gate of ADR-044 does, and give each layer new weights for each pass. The layers must then keep their state apart from their weights, and each pass still reads all 155 GB.
- Decode all weights to float32 once. That takes about 4 times the size of the checkpoint.
- Feed each of the 43 layers the reference's input, as the one-layer gate does. For the 301 tokens, those inputs take about 850 MB. The exact checks of ADR-044 already cover each layer kind.
- One tight limit for the whole model. The model amplifies float32 noise too much for that: see the table.

## Consequences

Measured on 2026-11-22 on the M5 Pro with Xcode 27.3 beta 2 and torch 2.15.0, release build. "The reference against itself" is the reference with its embeddings multiplied by (1 + 2^-23 n), with n from a normal distribution:

| Comparison | The reference against itself | The port against the reference |
| --- | --- | --- |
| Logits of the prompt pass, cosine | 1 - 9.2e-4 | 1 - 8.1e-3 |
| Logits of the 3 decode steps, cosine | 1 - 3.9e-4 to 1 - 4.6e-3 | 1 - 3.6e-4 to 1 - 4.9e-4 |
| Streams after the layers, lowest cosine | 1 - 6.7e-2 (after layer 30) | 1 - 3.1e-2 (after layer 24) |
| Top token | the same in all 4 passes | the same in the 3 decode steps |

- Over 43 layers the FP8 roundings amplify float32 noise far more than in one layer. Single logits of the reference move by more than 1. In the prompt pass, the port picks "." where the reference picks ",", and the reference itself rates the two 0.019 apart.
- So the GPU kernels of milestone 9 cannot be checked on the whole model against a tight limit either. Their checks must be exact per layer kind, as in ADR-044.
- The reference's top tokens fit the text. For example, after ".\n" it picks "-", the start of a list item, as the text has.
- On the small model with random weights, the logits match within 2e-7 of the largest logit of each pass. The top token is the same in all 7 passes. Mapped and copied weights give the same bits.
- Times of the whole-model test:

| Step | Before the read-ahead and the decode loops | After |
| --- | --- | --- |
| Prompt pass of 301 tokens | 520.7 s | 108.3 s |
| One decode step | 23.3 to 34.0 s | 4.3 to 5.8 s |
| The whole test | 604 s | 124 s |

- With only the read-ahead, the prompt pass took 323.3 s. The faster decode loops also speed up the one-layer gate: its layer runs went from 14.1, 16.3, 10.5 and 9.4 s to 5.3, 5.6, 4.3 and 4.3 s, with the same values.
- After the changes, the test uses 68 s of CPU time in 124 s. So the SSD reads now set the time of a prompt pass. The process peaks at 2.4 GB of its own memory. The file cache pages of the mapping add up to 14.6 GB of resident memory, which the OS can drop.
- The reference run with `--model` takes 387 s and up to 6.9 GB. The values take 13 MB in `tests/data/deepseek-v4-flash/model.safetensors`, through Git LFS.
- Open: the repack of the 11,008 expert records (ADR-042). Then milestone 9: the GPU kernels.
