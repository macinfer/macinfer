# ADR-100: Gemma 4 repack layout and Metal 4 GPU runner

Date: 2026-12-13
Status: Accepted

## Context

ADR-099 added `google/gemma-4-26B-A4B-it` as a supported model family (`"gemma4"`) and completed the offline SentencePiece tokenizer, synthetic fixtures, and CPU reference. On 2026-12-13 the owner approved downloading the official 51.6 GB checkpoint (`google/gemma-4-26B-A4B-it`, commit `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) and completing the real-model gates, repack support, chat template, Metal 4 kernels, GPU runner, and CLI integration.

Verification against the real checkpoint established these facts before GPU execution:

- Tokenizer parity: `BpeTokenizer` matched Hugging Face `tokenizers` on 10,000 of 10,000 strings from `models/gemma-4-26b-a4b-it/tokenizer.json` (262,144 tokens, 514,906 merges) in 38 ms (`tests/tokenizer/gemma4_tokenizer_test.cpp`).
- Real-layer CPU gate: layers 0 (sliding), 5, 17, and 29 (full global `attention_k_eq_v` with proportional RoPE) matched `transformers` v5.24.1 on a 1,056-token prompt plus 4 decode tokens from `docs/design.md`, with cosine similarity 1.0, max row error at most `4.83e-6`, and exact router indices on all 16 tested positions (`tests/model/gemma4_real_layer_test.cpp`).
- Chat format parity: `render_gemma4_pieces`, `encode_gemma4_prompt`, and `Gemma4Parser` matched `chat_template.jinja` character for character and token for token across chat, system, multi-turn, thinking, and tool-calling cases.

All GPU measurements below ran on an Apple M5 Pro, 24 GB unified memory, macOS 27.2.1 (26B131), Xcode 27.3 beta (`27C5035i`), release build.

## Decision

1. Repack each routed expert into one contiguous record containing two BF16 parts (`gate_up_proj` and `down_proj`) with zero weight conversion (`src/model/gemma4/weights.cpp`, `tools/repack/main.cpp`). Drop all 356 vision tower tensors. On `google/gemma-4-26B-A4B-it`, this produces 45.68 GB of experts (3,840 records of 11,894,784 bytes with 0 bytes of alignment padding) and 4.79 GB of fixed text weights (597 tensors), verified byte for byte in 56.3 s.
2. Add Gemma 4 Metal 4 kernels in `src/kernels/gemma4_params.h`, `src/kernels/gemma4_ops.h`, and `src/kernels/gemma4_attention.h`. Support both `head_dim` 256 sliding attention and `head_dim` 512 global attention (`attention_k_eq_v`, score scale 1.0, bfloat16 KV cache), fused decode expert `gate_up_proj` plus `gelu_pytorch_tanh` GeGLU, and fused decode `down_proj` weighted accumulation.
3. Size each sliding-window KV ring buffer to `min(max_context, sliding_window + prefill_chunk - 1)` rows. This lets a batched prompt chunk write all its keys and values in parallel before attention runs without overwriting any earlier position still inside the sliding window of the same chunk.
4. Process prompt expert groups in batches of up to `clamp(live_slots / 2, 1, 32)` experts inside one Metal command buffer per batch, overlapping SSD reads for the next batch via `ExpertStore::prefetch`, and use gated command buffer submission (`CommandQueue::submit_gated`) with a 250 microsecond poll window on decode segments so Metal encoding overlaps with SSD reads without contending with reader threads.
5. Wire `ModelFamily::Gemma4` into `macinfer pull` (`gemma-4-26b-a4b-it`), `macinfer chat-prompt`, `macinfer generate`, `macinfer chat`, and `macinfer bench` (`src/cli/main.cpp`, `src/generate/gemma4_conversation.cpp`, `src/model/gemma4/runner.cpp`), including `--effort` thinking mode and multi-turn KV cache reuse.

## Alternatives Considered

- Size the sliding KV ring buffer to `sliding_window` rows and run attention token by token during prefill. That prevented batched prefill whenever `prefill_chunk > 1` or caused ring collisions. Adding `prefill_chunk - 1` rows adds only 12 MB across all 25 sliding layers at default chunk size 64.
- Submit one command buffer per active expert during prompt prefill with a 20 ms decode spin window. On the real 128-token benchmark (`"Explain how Mixture-of-Experts models work..."`, `--temperature 0 --context 2048`), one-expert-per-submit prefill ran 38 prompt tokens in 6.441 s (5.9 tokens/s) and decode ran at 8.4 tokens/s. A 20 ms spin window cut prefill to 2.581 s (14.7 tokens/s) but slowed decode to 6.5 tokens/s because spinning contended with NVMe reader threads. Batching experts with prefetch, gated submission, and a 250 microsecond spin window improved prefill to 2.374 s (16.0 tokens/s, 2.71x faster) and decode to 9.0 tokens/s (10.2 tokens/s at 84.0% hit rate with thinking enabled).

## Consequences

- `google/gemma-4-26B-A4B-it` runs end to end on a 24 GB Apple M5 Pro with an automatic 11.85 GB expert cache (996 slots), matching the bfloat16-KV CPU reference within `1.21e-3` max row error and exact argmax agreement on every step of the synthetic GPU suite, with bit-identical output under forced eviction and `reset()`.
- ADR-101 covers `macinfer serve` integration on the shared server, rolling prefix checkpoints, decode overlap, and sampling speed.
