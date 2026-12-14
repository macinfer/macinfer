# ADR-099: Gemma 4 26B-A4B target and CPU reference

Date: 2026-12-12
Status: Accepted

## Context

ADR-037 set the target model list after gpt-oss-20b and excluded BF16-only releases because BF16 experts read more bytes than 4-bit experts. On 2026-12-12 the owner approved porting `google/gemma-4-26B-A4B-it`, the official Google BF16 mixture-of-experts (MoE) release under the Apache 2.0 license. The owner asked to build the tokenizer support, the CPU reference, and the synthetic fixture tests offline first, and to pause before downloading the checkpoint.

`google/gemma-4-26B-A4B-it` is 51.6 GB on disk. Its text model has these dimensions:

- 30 decoder layers, `hidden_size` 2,816, and `vocab_size` 262,144 with tied input and output embeddings.
- 25 sliding-window attention layers (`head_dim` 256, 16 query heads, 8 key-value heads, window 1,024, standard RoPE with `rope_theta` 10,000) and 5 global attention layers (`global_head_dim` 512, 16 query heads, 2 key-value heads, `attention_k_eq_v` true, proportional RoPE with `partial_rotary_factor` 0.25 and `rope_theta` 1,000,000).
- Parallel dense and sparse feed-forward blocks in every layer: a dense GeGLU block (`intermediate_size` 2,112) and 128 routed experts (`moe_intermediate_size` 704, 8 active per token), both using `gelu_pytorch_tanh`.
- Pre- and post-RMSNorm around attention, around each feed-forward branch, and after their sum. Each layer multiplies its final output by a learned `layer_scalar`.
- Query norm, key norm, weightless value norm, attention score scale 1.0, embedding scale `sqrt(hidden_size)`, and `final_logit_softcapping` 30.0.
- No per-layer embeddings (`hidden_size_per_layer_input` 0) and no cross-layer KV sharing (`num_kv_shared_layers` 0).

The routed experts hold 22.84 billion parameters, which is about 45.7 GB in BF16 (about 11.9 MB per expert record). The fixed text weights hold about 2.4 billion parameters (about 4.8 GB in BF16). One decode token reads about 7.65 GB of weights.

Unlike gpt-oss, DeepSeek-V4, Inkling-2-Mini, Qwen 4, and GLM-5.3-Flash, Gemma 4 does not use GPT-2 `ByteLevel` byte-pair encoding (BPE). Its `tokenizer.json` uses SentencePiece BPE: a `Replace` normalizer turns spaces into `▁` (U+2581), the BPE model sets `byte_fallback` to true with `<0x00>` through `<0xFF>` byte tokens, and the decoder replaces `▁` with spaces and fuses fallback bytes.

Hugging Face `transformers` v5.24.1, already pinned in the `fixtures` dependency group (ADR-066), includes `models/gemma4/modeling_gemma4.py`.

## Decision

1. Amend ADR-037 to add `google/gemma-4-26B-A4B-it` (official BF16) as a supported model family, with family ID `"gemma4"` and `config.json` `model_type` `"gemma4"`. Keep the rule that MacInfer never re-quantizes weights.
2. Run the text model only. Leave out the vision tower when repacking or loading text weights, as ADR-066 does for Inkling-2-Mini.
3. Extend `BpeTokenizer` in `src/tokenizer/` to support SentencePiece BPE alongside GPT-2 `ByteLevel` BPE. Support `Replace` normalizers, optional `Split` pre-tokenizers (including `Isolated` and `MergedWithPrevious`), `Metaspace` pre-tokenizers, `byte_fallback` with `<0xXX>` tokens, and SentencePiece decoding.
4. Build the CPU reference in `src/model/gemma4/` first, matching `Gemma4ForCausalLM` of `transformers` v5.24.1 on a small synthetic fixture model (`tests/fixtures/gemma4/`).
5. Pause before downloading `google/gemma-4-26B-A4B-it`. Real-model layer gates, `macinfer-repack` support, Metal 4 GPU kernels, and `macinfer serve` integration start after the owner approves the download.

## Alternatives Considered

- Target a partner NVFP4 build such as `nvidia/Gemma-4-26B-A4B-NVFP4` or `RedHatAI/gemma-4-26B-A4B-it-NVFP4` (16 to 17 GB). The owner chose the official Google BF16 release instead.
- Create a separate tokenizer class for SentencePiece BPE. `StreamDecoder`, generation sessions, and `macinfer serve` all take `BpeTokenizer`, and both formats share the same BPE merge engine. Extending `BpeTokenizer` keeps one interface for every family.
- Port the dense Gemma 4 models (`E2B`, `E4B`, `12B`, `31B`). MacInfer targets MoE models that stream cold experts from the SSD.

## Consequences

- `google/gemma-4-26B-A4B-it` has 45.68 GB of BF16 routed experts, so it exercises SSD expert streaming on 24 GB Macs.
- `BpeTokenizer` gains SentencePiece BPE support, which future Gemma or SentencePiece-based models can reuse.
- ADR-100, ADR-101, and ADR-102 record the BF16 expert repack layout, Metal 4 GPU kernels, shared server integration, split-KV decode attention, and memory watch.
