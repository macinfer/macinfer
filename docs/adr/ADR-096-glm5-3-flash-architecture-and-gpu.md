# ADR-096: GLM-5.3-Flash architecture, repack, and Metal runner

Date: 2026-12-07
Status: Accepted

## Context

Zhipu AI released `zai-org/GLM-5.3-Flash` (`model_type: "glm5_next"`), a 328.4 GB FP8 hybrid language model. Tracking issue #26 adds this family to MacInfer without changing the kernels of earlier families.

The model has 45 layers of two layer types and 4-stream manifold hyper-connections (`hc_mult = 4`). Thirty-four layers use Kimi Delta Attention (KDA), a gated linear attention layer with per-channel decay and a short depthwise convolution. Eleven layers use DeepSeek Sparse Attention (DSA), a multi-head latent attention layer without rotary position embeddings (`qk_rope_head_dim = 0`). A learned top-k indexer selects at most 2,048 positions for each DSA layer.

The feed-forward blocks are also hybrid. Layers 0 through 2 are dense SwiGLU layers with no routed experts (`first_k_dense_replace = 3`). Layers 3 through 44 are 42 mixture-of-experts layers with 288 routed experts (8 active per token) and 1 shared expert. Every FP8 weight uses float32 block scales of 128 by 128 weights.

## Decision

1. MacInfer runs GLM-5.3-Flash from its official FP8 checkpoint without re-quantizing weights. `macinfer pull` knows the release as `glm-5.3-flash` at commit `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.
2. `experts::RepackSpec` adds an optional `expert_layers` list. `macinfer-repack` packs routed experts only for layers 3 through 44 and puts dense layers 0 through 2 in `fixed.safetensors`.
3. A self-contained CPU reference (`src/model/glm5_next/`) matches Hugging Face `transformers 5.26.0` on random-weight fixtures (`tests/fixtures/glm5_next/`).
4. The Metal 4 runner (`src/kernels/glm5_next_*.h` and `src/model/glm5_next/gpu_runner.cpp`) stores compressed float32 KV latent vectors (`[max_context, kv_lora_rank]`) instead of expanded keys and values. Because DSA has no rotary embeddings, the runner absorbs `W_k` into the queries (`q_abs = W_k^T q`). Attention reads the latent cache directly and expands outputs through `W_v`. At 65,536 context across 11 DSA layers, the compressed cache uses 1.48 GB instead of 47.2 GB.
5. The top-k indexer kernel (`glm5_next_topk`) converts signed float32 scores into order-preserving unsigned 32-bit radix keys before selecting the top `index_topk` positions.
6. The chat format, streaming parser, conversation loop, shared server format (`glm5-next`), and CLI commands port `chat_template.jinja` and `generation_config.json` from the release. Control tokens and user text encode separately so pasted control tokens stay plain text.

## Alternatives Considered

- Expand K and V into a standard per-head cache for DSA layers. That cache needs 47.2 GB at 65,536 context, which exceeds 24 GB unified memory Macs.
- Reuse DeepSeek-V4 or Qwen 4 kernels directly. Sharing kernels risks regressions in existing families and complicates per-channel KDA decay and NoPE MLA weight absorption.
- Treat dense layers 0 through 2 as 1-expert MoE layers during repack. Keeping them in `fixed.safetensors` avoids SSD streaming for layers that every token uses.

## Consequences

Measurements ran on an Apple M5 Pro (24 GB RAM), macOS 27.2.1 (26B131), and Xcode 27.3 (`27C5035i`).

- CPU reference (debug build with sanitizers): every layer matches `transformers 5.26.0` within `2e-5`, and full-model logits match within `1e-4` across 13 tests.
- Real checkpoint layers on CPU against `transformers 5.26.0` (release build, 18 tokens, `Glm5NextRealLayer`): layer 0 (dense KDA) matches within `2.27e-7`, layer 3 (MoE DSA) within `2.86e-6`, and layer 4 (MoE KDA) within `1.14e-7`.
- Metal GPU runner (debug build): logits match the CPU reference within `2.19e-6` on the small model fixture across 5 GPU tests. State reset, rolling and entry state restore, small-cache expert eviction, and batched prompt prefill match within tolerance.
- Live `macinfer serve` on the real checkpoint (release build, `--context 2048`): `POST /v1/messages` answered `2 + 2 = 4`, and a follow-up `POST /v1/chat/completions` request answered `2 + 2 + 3 = 7` with 28 of 37 prompt tokens reused from cached KDA and DSA state.
- Real checkpoint repack (release build): `experts.bin` is 304.48 GB (+0.124 GB alignment, slot size 25,182,208 bytes), `fixed.safetensors` is 15.23 GB (1,425 tensors), and 2,107 vision and MTP tensors are left out. Byte-for-byte verification passed in 481.5 s.
- Real checkpoint before optimization (release build, `--effort off --context 2048 --temperature 0`, 2.74 GB automatic cache): a 21-token prompt took 34.524 s (0.6 tokens/s). Decode ran at 0.4 tokens/s across 8 tokens (`2 + 2 = 4`) and read 206.47 GB from SSD (1,209 hits, 8,199 misses).
- Real checkpoint after optimization (next-layer decode prefetch, batched prompt prefill with default chunk 128, `store->end_token()`, and `CacheWatch` shrinking): the same 21-token prompt took 13.516 s (1.6 tokens/s, 2.55x faster). Decode ran at 0.5 tokens/s (`2 + 2 = 4`) and read 145.00 GB from SSD (3,399 hits with 3,394 prefetch hits, 2,136 misses). The cache shrank from 2.69 GB to 2.17 GB under memory pressure.
- Longer prompt scaling (126 tokens, same flags): prefill took 33.312 s (3.8 tokens/s, 6.3x faster than the 0.6 tokens/s baseline). Expert reads recorded 11,787 hits (11,782 prefetch) and 4,164 misses.
- Future optimization work: decode speed on 24 GB Macs is SSD-bandwidth bound (about 7 GB of cold experts per token at 2.17 GB cache). Larger unified-memory Macs (64 GB and up) hold more experts in RAM and achieve higher decode hit rates.
