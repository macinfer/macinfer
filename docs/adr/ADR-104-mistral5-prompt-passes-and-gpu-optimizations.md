# ADR-104: Mistral 5 batched prompt passes, bfloat16 caches, and GPU optimizations

Date: 2026-12-27
Status: Accepted

## Context

ADR-103 added support for Mistral 5 NemoChonk Nano and Flash. In that first build, `macinfer bench` on an Apple M5 Pro with 24 GB of RAM read 1,016 prompt tokens at 11 tokens/s. It then decoded 256 greedy tokens at 10.7 tokens/s. Profiling and code review found seven bottlenecks and correctness defects across the runner, kernels, tokenizer, and server:

1. `GpuRunner::prompt()` ran `decode()` one token at a time and read routed experts separately for each prompt token.
2. Sparse MQA stored KV and indexer caches in float32, and each block allocated its own indexer scratch buffers.
3. Loading the GPU runner also mapped `experts.bin` on the host, kept `fixed.safetensors` mapped, and left slack in 1 GiB weight arenas.
4. `mistral5_sparse_mqa_attention` synchronized after every cached token, `mistral5_topk` ran 34 binary-search passes, and `mistral5_experts_w2_sum` ran sequentially per output tile.
5. `mistral5_matvec_bf16` read weights through 8-byte aligned `ushort4` pointers, and `GpuRunner` lacked `settle()` recovery after a failed step.
6. Loading `tekken.json` built a full DOM tree in RAM, and special-token scanning hashed substrings across every candidate length.
7. `Mistral5Format` cached malformed or truncated tool-call turns in `AnswerMemory`, `macinfer pull` skipped `params.json` when an unrecognized `config.json` existed, and `mistral-5-flash` recommended 24 GB of RAM.

## Decision

1. Add Metal 4 `matmul2d` BF16 and native `Mxfp4Tensor` prompt kernels in `src/kernels/mistral5_matmul.h` and `src/kernels/mistral5_prompt.h`. Process prompts in passes of up to 512 tokens, borrow workspace slots through `ExpertStore::lend()`, and stream frequency-ordered expert sub-batches within each layer quota.
2. Store Sparse MQA `k_cache`, `v_cache`, and `idx_k_cache` in bfloat16, and share one pair of indexer score and position buffers across all blocks.
3. Skip `RepackedExperts::open()` on the GPU path, size fixed-weight Metal buffers without arena slack, read untied embeddings by file offset, and unmap `fixed.safetensors` after load.
4. Encode each decode segment ahead behind a shared event gate with two parameter arenas and a 200-microsecond poll spin (ADR-051). Fuse post-mixer shared expert projections, shortcut router projections, and six-expert prefetch guesses into parallel kernel waves.
5. Rewrite `mistral5_sparse_mqa_attention` to stride 8 SIMD groups with one merge barrier, and replace `mistral5_topk` with a four-pass 8-bit radix histogram select. Parallelize `mistral5_router` across 32 lanes, parallelize `mistral5_experts_w2_ranked` across all `k` active experts, fuse rank reduction with `latent_norm`, and use `packed_ushort4` BF16 loads.
6. Add opt-in `--cache-bonus` support for Mistral 5 across `chat`, `generate`, `serve`, and `bench` (default 0 for exact routing). Add upfront token validation and `settle()` recovery in `GpuRunner`, and delegate aligned CPU reference linear calls to `src/cpu/` NEON routines.
7. Parse `tekken.json` with a streaming SAX handler, match special tokens through a byte trie, and encode multi-turn user deltas in three pieces. Drop malformed tool turns from `AnswerMemory`, prefer `params.json` in `macinfer pull` for Mistral 5, and set `recommended_ram_gb` to 64 GB for `mistral-5-flash`.

## Alternatives Considered

1. Wrap `fixed.safetensors` directly with `newBufferWithBytesNoCopy` and send keep-awake pings without a gated command buffer. We rejected ungated dual-queue pings because Metal delays the next main-queue launch by up to 90 ms without a waiting gated command buffer (ADR-051). Exact-sized `new_shared_buffer` arenas with `fixed.safetensors` unmapped keep fixed weights wired and release 10.00 GB of file-backed pages.
2. Use one shared expert cache pool (`shared_pool = true`) and acquire all active prompt experts of a layer in one sub-batch. We rejected this option because the final five layers of a 512-token pass evicted earlier layers from an 8.3 GB cache. Keeping per-layer quotas and ordering sub-batches from rarest to most frequent leaves the hottest prompt experts resident in every layer.

## Consequences

1. All 940 unit and command tests pass in the debug build with AddressSanitizer and UndefinedBehaviorSanitizer enabled. On the synthetic Mistral 5 fixture, GPU logits match the CPU reference within `3.58e-6`, and batched prompt passes match token-by-token prefill within `2e-4`.
2. On an Apple M5 Pro (20 GPU cores, 24 GB RAM, macOS 27.2.1, Xcode 27.3 build `27C5035i`), release `macinfer bench` on `mistral-5-nano` improved across both phases. Prompt speed on 1,016 tokens rose from 11 tokens/s (94.54 s) to 139 tokens/s (7.31 s), a 12.6x speedup. Exact decode speed across 256 greedy tokens rose from 10.7 tokens/s to 16.5 tokens/s on an 8.32 GB expert cache (87.0% hit rate, zero shrinks).
3. With `--cache-bonus 0.08`, `macinfer bench` on the same M5 Pro reached 20.5 tokens/s decode (93.8% hit rate, 5,550 misses). Sparse MQA KV and indexer cache memory at 65,536 positions dropped in half to 0.67 GB on Nano and 1.01 GB on Flash.
