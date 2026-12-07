# ADR-096: GLM-5.3-Flash architecture, repack, and Metal runner

Date: 2026-12-07
Status: Accepted

## Context

Zhipu AI released `zai-org/GLM-5.3-Flash` (`model_type: "glm5_next"`), a 328.4 GB FP8 hybrid language model. Tracking issue #26 adds this family to MacInfer without changing the kernels of earlier families.

The model has 47 layers of two layer types. Thirty-six layers use Kimi Delta Attention (KDA), a gated linear attention layer with per-channel decay and a short depthwise convolution. Eleven layers use DeepSeek Sparse Attention (DSA), a multi-head latent attention layer without rotary position embeddings (`qk_rope_head_dim = 0`). A learned top-k indexer selects at most 2,048 positions for each DSA layer.

The feed-forward blocks are also hybrid. Layer 0 is a dense SwiGLU layer with no routed experts. Layers 1 through 46 are mixture-of-experts layers with 128 routed experts (6 active per token) and 1 shared expert. Every FP8 weight uses float32 block scales of 128 by 128 weights.

## Decision

1. MacInfer runs GLM-5.3-Flash from its official FP8 checkpoint without re-quantizing weights. `macinfer pull` knows the release as `glm-5.3-flash` at commit `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.
2. `experts::RepackSpec` adds an optional `expert_layers` list. `macinfer-repack` packs routed experts only for layers 1 through 46 and puts layer 0 dense weights in `fixed.safetensors`.
3. A self-contained CPU reference (`src/model/glm5_next/`) matches Hugging Face `transformers 5.26.0` on random-weight fixtures (`tests/fixtures/glm5_next/`).
4. The Metal 4 runner (`src/kernels/glm5_next_*.h` and `src/model/glm5_next/gpu_runner.cpp`) stores compressed float32 KV latent vectors (`[max_context, kv_lora_rank]`) instead of expanded keys and values. Because DSA has no rotary embeddings, the runner absorbs `W_k` into the queries (`q_abs = W_k^T q`). Attention reads the latent cache directly and expands outputs through `W_v`. At 65,536 context across 11 DSA layers, the compressed cache uses 1.48 GB instead of 47.2 GB.
5. The top-k indexer kernel (`glm5_next_topk`) converts signed float32 scores into order-preserving unsigned 32-bit radix keys before selecting the top `index_topk` positions.
6. The chat format, streaming parser, conversation loop, shared server format (`glm5-next`), and CLI commands port `chat_template.jinja` and `generation_config.json` from the release. Control tokens and user text encode separately so pasted control tokens stay plain text.

## Alternatives Considered

- Expand K and V into a standard per-head cache for DSA layers. That cache needs 47.2 GB at 65,536 context, which exceeds 24 GB unified memory Macs.
- Reuse DeepSeek-V4 or Qwen 4 kernels directly. Sharing kernels risks regressions in existing families and complicates per-channel KDA decay and NoPE MLA weight absorption.
- Treat layer 0 as a 1-expert MoE layer during repack. Keeping layer 0 in `fixed.safetensors` avoids SSD streaming for a dense layer that every token uses.

## Consequences

Tests ran on an Apple M5 Pro (24 GB RAM), macOS 27.2.1 (26B131), and Xcode 27.3 (`27C5035i`), with the debug build and sanitizers enabled.

- CPU reference: every layer matches `transformers 5.26.0` within `2e-5`, and full-model logits match within `1e-4` across 13 tests.
- Metal GPU runner: logits match the CPU reference within `2.19e-6` on the small model fixture across 4 GPU tests. State reset, rolling and entry state restore, and small-cache expert eviction match bit for bit.
- Repack, family detection, catalog, chat format, parser, conversation, and server format tests pass serially.
- Not done yet: downloading, repacking, and benchmarking the real 328.4 GB checkpoint need a machine with enough free SSD space.
