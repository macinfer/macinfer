# ADR-044: The DeepSeek-V4 CPU reference passes the one-layer gate on the real weights

Date: 2026-11-22
Status: Accepted

## Context

Milestone 8 builds a CPU reference of DeepSeek-V4-Flash and compares it with DeepSeek's own reference code (ADR-042). ADR-043 recorded the first parts. This ADR records the other parts, the gate on the real weights, and the decisions that came up on the way.

The download of the `0731` checkpoint ended on 2026-11-22. All 74 files match the sizes and hashes of Hugging Face.

## Decision

1. The CPU reference in `src/model/deepseek_v4/` has these new parts:
   - `norm`: the RMS norm, with its sum in double (ADR-043).
   - `compressor`: the compressed cache entries of the CSA and HCA layers.
   - `indexer`: the Lightning Indexer of the CSA layers.
   - `attention`: now all three kinds. A token reads its window, then the compressed entries of the chunks that end at or before it. HCA reads all of them, CSA the 512 entries that the indexer picks.
   - `moe`: the routing by token ID and by score, the FP4 routed experts and the FP8 shared expert.
   - `layer`: one decoder layer with its two hyper-connection mixes.
   - `weights`: reads one layer from the checkpoint.
2. The reference's compressor has one code path for a prompt from position 0 and one for a single decode token. Both compute the same entries. The port feeds every pass through the state of the decode path, one token at a time. So a pass of the port can start at any position.
3. The loader finds each tensor by the name in the reference code, for example `layers.2.attn.compressor.ape`. It decodes BF16 to float32 and keeps the FP8, FP4, E8M0 and int64 bytes as stored. It checks the dtype and shape of every tensor against the configuration.
4. The fixture script makes a small model with random weights. It has 4 layers, one of each layer kind of V4-Flash, and the names and formats of the real checkpoint. So the tests of the small model also test the loader. With `--real`, the script runs layers 0, 2, 3 and 4 of the checkpoint on 2,310 tokens of real text: BOS, then `docs/design.md`. With `--noise`, it measures how far the reference moves from its own result.
5. The script's stand-in for the Hadamard transform now runs the butterflies of the C++ port, in the same order. ADR-043 used a matrix product. The CUDA kernel sums in an order of its own, so neither order is the order of the real kernel. With the same order, the FP4 rounding after the transform gets the same values, and the test asks for the same bits.
6. The gate has two kinds of checks:
   - Exact checks, where float32 noise cannot grow: the experts on the reference's own input, the sets of experts and of indexer entries, and the compressed entries. The limits sit just above float32 noise, or they ask for equality.
   - Whole-run checks: the attention, expert and layer outputs over the whole run. The limits sit about 10 times above the reference's own noise floor on this fixture.
7. The limits come from these measurements, not from mini-infer's parity tests (ADR-042, decision 6).
8. A debug build skips the gate on the real weights, because one layer takes about 4 minutes there. The tests of the small model run the same code under the sanitizers.

## Alternatives Considered

- One limit for the whole run, as in the gate of gpt-oss-20b. The FP8 roundings amplify float32 noise: a value next to a rounding edge rounds to the neighbor value. If its input moves by one float32 step, the reference itself moves its expert output by up to 1 - 4.4e-4 in cosine similarity. With the routing weight after w2 instead of before it, the port stays within 1 - 6.1e-4 of the reference. So a limit for the whole run cannot tell that error from honest noise.
- Store the attention input of every position, to check the attention alone. That takes 38 MB per layer. The attention matches within 1 - 3.2e-6 over the whole run.
- Random token IDs. Real text gives the attention and the indexer the score patterns of real use.

## Consequences

Measured on 2026-11-22 on the M5 Pro with Xcode 27.3 beta 2 and torch 2.15.0, release build. Each value is the lowest cosine similarity over the 37 kept positions:

| Check | Layer 0: window, hash | Layer 2: CSA, hash | Layer 3: HCA, scored | Layer 4: CSA, scored |
| --- | --- | --- | --- | --- |
| Experts on the reference's input | 1 - 4.6e-14 | 1 - 1.4e-14 | 1 - 1.6e-14 | 1 - 1.2e-14 |
| Positions with other experts or other indexer entries | 0 | 0 | 0 | 0 |
| Compressed entries | (none) | 1 - 5.2e-6 | 1 - 1.2e-14 | 1 - 1.6e-7 |
| Attention over the run | 1 - 3.2e-7 | 1 - 1.4e-6 | 1 - 1.4e-7 | 1 - 3.2e-6 |
| Experts over the run | 1 - 4.3e-5 | 1 - 4.1e-4 | 1 - 1.3e-4 | 1 - 3.6e-4 |
| Layer output over the run | 1 - 4.2e-5 | 1 - 7.7e-5 | 1 - 4.9e-6 | 1 - 9.9e-5 |
| The reference against itself: experts | 1 - 2.8e-6 | 1 - 4.4e-4 | 1 - 7.4e-5 | 1 - 2.7e-4 |
| The reference against itself: layer output | 1 - 2.4e-6 | 1 - 1.1e-4 | 1 - 8.0e-7 | 1 - 7.5e-5 |
| Run of 2,310 tokens | 14.1 s | 16.3 s | 10.5 s | 9.4 s |

"The reference against itself" is the reference with its input streams multiplied by (1 + 2^-23 n), with n from a normal distribution. In layer 0 the FP8 rounding of the attention input absorbs that change, so its noise floor is lower than the port's noise.

- The exit of milestone 8 holds: one layer of each of the four kinds matches the reference on the real weights.
- On the experts' own input, the largest difference is 7.7e-7 of the largest value of a position. The indexer keys of the CSA layers have a cosine similarity of exactly 1.
- The router orders the experts by score plus bias. At two positions of layer 4, two experts with nearly the same score swap places. The gate compares the sets, because the sum over the experts does not depend on their order.
- On the small model, the attention matches within 2.2e-7 and the experts match bit for bit. Its random weights let the streams grow to about 500. So a small value carries the noise of the large values of its token, and the comparison uses the largest value of each token. In that measure, the layer output matches within 1.3e-6 in a release build and 6e-7 in a debug build. The reference's own float32 output differs from a float64 run by up to 1.5e-6.
- Five errors were put into the port on purpose, one at a time: no `ape` scores, no overlap shift, no ReLU in the indexer, the routing weight after w2, and an HCA token that reads a future entry. The tests fail for each of them. On the real layer 4, the routing weight after w2 fails only the exact check (1 - 3.5e-4).
- The debug run of all 4 real layers took 15.7 minutes and found no sanitizer error. The gate holds one layer at a time: 3.6 GB of weights and a peak of 5.2 GB.
- The fixtures in `tests/fixtures/deepseek_v4/` grow to 7.9 MB. The real-layer values take 19.7 MB in `tests/data/deepseek-v4-flash/layers.safetensors`, through Git LFS.
- Open: the forward pass of the whole model (embedding, 43 layers, output head), and the repack of the 11,008 expert records (ADR-042). The GPU kernels follow in milestone 9.
