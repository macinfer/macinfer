# ADR-103: Mistral 5 NemoChonk architecture, repack, Metal 4 kernels, and Tekken v15

Date: 2026-12-18
Status: Accepted

## Context

Mistral released two Mistral 5 NemoChonk preview checkpoints on 2026-12-16: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (63.3 GB download) and `mistralai/NemoChonk-Flash-422B-A24B-Preview` (258.3 GB download). Both models share one text architecture (`mistral5`). Five details differ from earlier MacInfer families:

1. Checkpoints use `params.json`, `consolidated.safetensors.index.json`, and `tekken.json` instead of Hugging Face `config.json` and `tokenizer.json`.
2. Each token travels through three wide residual streams (parallel hidden-state channels with learned read, write, and forget gates).
3. Sublayers follow a `hybrid_layer_pattern` string. Each block pairs a Gated DeltaProduct (GDP) linear attention mixer (`M`) or NoPE Sparse Multi-Query Attention mixer (`*`) with an optional dense (`-`) or Mixture of Experts (`E`) sublayer. Dense sublayers use their own `layers.<ffn_sublayer>.*` namespace. Shortcut MoE sublayers fuse into the preceding mixer's `layers.<mixer_sublayer>.*` namespace in both Nano and Flash checkpoints.
4. In a shortcut MoE sublayer, the router and routed experts read from pre-mixer streams, while the shared expert reads from post-mixer streams. Routed experts run inside a latent bottleneck using packed OCP MXFP4 weights (`w1` and `w2` with E8M0 scales). Fixed projections stay in BF16.
5. Tokenization uses Tekken v15 (base64 byte vocabulary, a PCRE2 split pattern, 1000 control tokens at IDs 0 through 999, and tiktoken byte-pair merging). Chat turns use v15 control tokens (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[TOOL_RESULTS]`, and `</s>`).

Nano applies load-balancing bias in score space (`sigmoid(logits) + bias`) with no GDP decay floor. Flash applies bias in logit space (`logits + bias`) and clamps GDP log-decay at `-20.0`. Both checkpoints also ship NVIDIA FP8 hint scales (`*.qscale_weight`), vision encoder tensors, and multi-token prediction tensors (`mtp_*`) that text inference ignores.

## Decision

1. Place the Mistral 5 CPU reference, repack rules, and GPU runner in `src/model/mistral5/` without changing other model families.
2. Detect Mistral 5 from `params.json` (or a converted `config.json`) in `src/model/family.cpp`. Accept `consolidated.safetensors.index.json` in `Checkpoint::open()`.
3. Repack fixed BF16 and F32 text tensors into `macinfer/fixed.safetensors`. Pack each routed expert (`w1.weight`, `w1.weight_scale`, `w2.weight`, `w2.weight_scale`) into `macinfer/experts.bin` on 4 KiB boundaries without re-quantizing. Omit vision, MTP, and `*.qscale_weight` tensors.
4. Add self-contained Metal 4 kernels in `src/kernels/mistral5_{params,common,ops,gdp,dsa}.h` and include them in `engine.metal`. Stream routed experts through `ExpertStore` with prefetching and `CacheWatch`. Save GDP rolling state and Sparse MQA caches for prefix reuse in `macinfer serve`.
5. Add `Mode::Tekken` inside `BpeTokenizer` (`src/tokenizer/bpe.cpp`) so every command and server path loads `tekken.json` directly. Add the Mistral v15 chat format, streaming parser, conversation loop, shared server format (`mistral5`), and CLI support for `pull`, `chat`, `generate`, `serve`, `bench`, `info`, `chat-prompt`, `tokenize`, and `detokenize`.
6. Register `mistral-5-nano` and `mistral-5-flash` in `src/hub/catalog.cpp`, pinned to the official Hugging Face commits.

## Alternatives Considered

1. Add a separate `TekkenTokenizer` class outside `BpeTokenizer`. We rejected this option because `StreamDecoder`, `shared::ChatFormat`, the HTTP server, and the CLI all take `BpeTokenizer`. Adding `Mode::Tekken` alongside `Mode::ByteLevel` and `Mode::SentencePiece` reuses the serving stack with no wrapper layer.
2. Convert `params.json` and `tekken.json` to Hugging Face formats during `macinfer pull`. We rejected this option because native readers open local Mistral checkpoints directly with no conversion step.
3. Dequantize MXFP4 routed experts to BF16 during repack. We rejected this option because MacInfer never re-quantizes checkpoint weights. Keeping MXFP4 also cuts routed expert storage and SSD traffic by four times.

## Consequences

1. Both NemoChonk Nano (57.9 GB repacked) and NemoChonk Flash (248.3 GB repacked) run through the same code path. This includes Flash logit-space router bias and GDP decay clamping.
2. On the synthetic 4-block fixture (`tests/fixtures/mistral5/`), the CPU reference matches the Python reference within `2e-5` per block and `5e-5` on logits. The Metal 4 GPU runner matches the CPU reference within `3.81e-6`.
3. `GpuRunner::prompt()` currently runs `decode()` one token at a time. A later ADR can add batched prompt kernels to group expert reads across prompt tokens after real-weight profiling.
4. Real-checkpoint testing on `mistralai/NemoChonk-Nano-95B-A7B-Preview` (commit `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`) succeeded on an Apple M5 Pro (20 GPU cores, 24 GB RAM, macOS 27.2.1, Xcode 27.3 build `27C5035i`). `macinfer-repack` wrote 47.92 GB of experts and 10.00 GB of fixed weights in 55.9 s, omitted 2,461 non-text tensors, and matched every byte against the checkpoint. `macinfer bench` measured 11 tokens/s on the 1,016-token prompt and 10.7 tokens/s across 256 greedy decode tokens. The runner held 8.51 GB of fixed weights and 7.34 GB of expert cache after memory pressure shrank the cache, with 303,484 expert hits and 52,396 misses. Flash real-weight testing remains a follow-up step.
