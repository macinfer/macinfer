# MacInfer Design

MacInfer is a C++23 and Metal 4 inference engine for mixture-of-experts (MoE) language models on Apple silicon. A mixture-of-experts model splits each feed-forward layer into many specialist subnetworks called experts, and activates only a few experts per token. MacInfer keeps the fixed weights (all weights outside routed experts) and the most used experts in unified RAM. It streams the other experts from the SSD.

The first comment of each source file in `src/` names the section of this document that it implements. Detailed decisions and benchmark runs live in `docs/adr/`.

## Goals and non-goals

MacInfer runs large open-weight MoE models on standard Apple silicon Macs with 16 GB to 24 GB of RAM. It uses the official weights as published.

Goals:

- Run official 4-bit, 8-bit, and BF16 MoE releases without re-quantization (MXFP4, NVFP4, MXFP8, FP8 with block scales, and BF16).
- Stream cold experts from the internal NVMe SSD and overlap SSD reads with GPU math.
- Support every Apple silicon Mac from the M2 family onward (see [ADR-081](adr/ADR-081-supported-macs-m2-and-later.md)). Keep the default arm64 build target and guard features newer than the M2 behind runtime feature tests.
- Before you optimize kernels, match the reference implementation of each supported model. Compare teacher-forced logits (raw next-token scores on fixed inputs) and greedy decoding (always the highest-scoring token).
- Provide a local CLI (`macinfer`) and a local HTTP server (`macinfer serve`) with prompt-state reuse. When other apps need RAM, give memory back to macOS.

Non-goals:

- Custom low-bit re-quantization of BF16-only checkpoints (see [ADR-037](adr/ADR-037-target-models.md)).
- Training, fine-tuning, or non-macOS platforms.
- Unauthenticated network access. `macinfer serve` listens on `127.0.0.1` only.

## Performance model

Token generation (decode) reads every active weight once per token. When all experts fit in RAM, memory bandwidth sets the speed ceiling. Suppose that a model reads $W$ gigabytes of weights and KV cache (stored attention keys and values) per decode token. The chip has a measured RAM bandwidth of $B_{\text{RAM}}$. Its resident decode ceiling is $B_{\text{RAM}} / W$ tokens per second.

When the expert cache holds only part of the experts, each cache miss reads one expert record from the SSD. Suppose that a token has $M$ misses on average, each a record of $S$ bytes, and that the cold SSD bandwidth is $B_{\text{SSD}}$. Then the SSD read floor is $M \cdot S / B_{\text{SSD}}$ seconds per token. MacInfer models both limits in `macinfer info`, `macinfer plan`, and `macinfer profile-report`. It uses Apple's published bandwidth for the current chip ([ADR-011](adr/ADR-011-ram-bandwidth-per-chip.md)) or the rate measured by `bench_calibrate_ram` ([ADR-001](adr/ADR-001-machine-baseline.md)).

Prompt processing (prefill) processes many tokens in one pass (up to 2,048 tokens by default on the GPU). Each pass loads every weight and routed expert once for all tokens in the pass, which turns SSD-bound token-by-token reads into compute-bound matrix multiplications.

## Architecture

MacInfer compiles into one static library, `macinfer_engine`, linked by `macinfer`, `macinfer-repack`, the benchmarks, and the test binary. Each subsystem maps to one folder under `src/`:

- `src/core/`: error handling (`std::expected`), logging, safetensors reader and writer, aligned file I/O, CPU dequantization decoders, chip bandwidth table, and CPU timing intervals.
- `src/metal/`: Metal device setup and a Metal 4 command queue with timeline events. It also holds residency sets (GPU buffer lists pinned in memory), the `engine.metallib` pipeline cache, GPU timestamps, and dispatch helpers.
- `src/cpu/`: NEON and Accelerate CPU math used as the bit-exact reference before GPU kernels land.
- `src/kernels/`: Metal Shading Language kernels compiled into one `engine.metallib` library.
- `src/experts/`: repacked expert file format, expert table, cache eviction policy, Metal buffer slot pool, multi-threaded SSD reader, prefetch scheduler, routing traces, and the memory watch.
- `src/model/`: shared KV cache, fixed-weight loader, model family detector (`family.hpp`), and one subfolder per model family (`gpt_oss/`, `deepseek_v4/`, `inkling2/`, `qwen4/`, `glm5_next/`, `gemma4/`, `mistral5/`).
- `src/tokenizer/`: PCRE2 JIT pre-split, flat-table byte-level BPE and Tekken v15 (`tekken.json`), streaming UTF-8 decoder, model chat formats, and output parsers for reasoning and tool calls.
- `src/sampler/`: greedy, temperature, and top-p sampling.
- `src/generate/`: token loop, single-prompt session, multi-turn conversation state, prefix checkpoints, and SSD conversation slots.
- `src/server/`: the local HTTP server (`macinfer serve`). It serves the Anthropic Messages API (`POST /v1/messages`), the OpenAI Chat Completions API (`POST /v1/chat/completions`), the OpenAI Responses API (`POST /v1/responses`), the model list (`GET /v1/models`), and the control API (`/macinfer/v1/`). All three APIs share the prompt tokens, the answer memory and the engine. One server in `src/server/shared/` runs every model family. Each family gives its chat format and its output parser in `src/server/deepseek_v4/`, `src/server/inkling2/`, `src/server/qwen4/`, `src/server/glm5_next/`, `src/server/gemma4/`, or `src/server/mistral5/`. See [ADR-062](adr/ADR-062-macinfer-serve.md), [ADR-077](adr/ADR-077-inkling-2-mini-serve.md), [ADR-089](adr/ADR-089-serve-openai-chat-completions.md), [ADR-090](adr/ADR-090-serve-openai-responses.md), [ADR-093](adr/ADR-093-shared-code-for-new-families.md), [ADR-095](adr/ADR-095-one-server-for-every-family.md), [ADR-101](adr/ADR-101-gemma-4-serve.md), and [ADR-103](adr/ADR-103-mistral5-nemochonk-architecture-and-gpu.md).
- `src/hub/`: model downloads for `macinfer pull`. It holds the Hugging Face Hub API, checksums, resumable downloads, and the catalog of short model names ([ADR-087](adr/ADR-087-macinfer-pull.md)). It also gives the size, the state and the removal of model folders for `macinfer models` and `macinfer rm` ([ADR-088](adr/ADR-088-model-folders-on-the-ssd.md)).
- `src/profile/`: per-token profile row types and `macinfer profile-report`.
- `src/cli/`: the `macinfer` command-line interface.

## Expert streaming

### On-disk layout

Official Hugging Face checkpoints store expert weight tensors and quantization scales (per-block scale factors) across multiple safetensors shards (split weight files). `macinfer-repack` runs a one-time lossless repack into `<model_dir>/macinfer/`:

- `fixed.safetensors`: embeddings, norms, attention weights, routers, shared experts, and output head. These weights stay resident in RAM.
- `experts.bin`: routed experts stored as contiguous, page-aligned records so one `pread` with `F_NOCACHE` loads everything one expert needs (codes, scales, and any biases).
- `experts.json`: record offsets, sizes, shapes, and format metadata.

`macinfer-repack` reads every byte back and compares it with the source checkpoint so no weight value changes.

### Cache, slot pool, and prefetch

At startup, the engine calculates the expert cache size from Metal's `recommendedMaxWorkingSetSize` unless `--cache-gb` overrides it. `gpt-oss` subtracts fixed weights, KV cache, runner work buffers, and a 1 GiB margin, capped at the total expert size. DeepSeek-V4 and Inkling-2-Mini subtract fixed weights, state buffers, and a 2 GiB margin. For Inkling-2-Mini, `serve` also reserves RAM for rolling checkpoints and a parked conversation. The slot pool allocates Metal shared buffers backed by residency sets. For Inkling-2-Mini, two slot pools match the two expert record sizes (NVFP4 and MXFP8, see [ADR-076](adr/ADR-076-inkling-2-mini-two-slot-sizes.md)).

When a layer's router selects experts, hits stay in RAM, and misses go to a pool of reader threads in priority order. The readers use `F_NOCACHE`, which bypasses the macOS page cache and so prevents double buffering. Demand reads run ahead of prefetch guesses ([ADR-006](adr/ADR-006-prefetch-reads.md)). While the GPU runs layer $L$, a lookahead router picks likely experts for layer $L + 1$, and the engine prefetches them. For DeepSeek-V4, an optional fitted linear ridge correction (`predictor.safetensors`, [ADR-064](adr/ADR-064-v4-guess-predictor.md)) can correct those picks.

When other apps compete for RAM and macOS starts to swap, the memory watch in the DeepSeek-V4 and Inkling-2-Mini runners finds memory waits. It then returns whole cache blocks to macOS ([ADR-056](adr/ADR-056-v4-cache-gives-memory-back.md), [ADR-072](adr/ADR-072-inkling-2-mini-cache-gives-memory-back.md), [ADR-078](adr/ADR-078-inkling-2-mini-memory-watch-in-prompt-passes.md)). For DeepSeek-V4 decode, optional cache-aware routing (`--cache-bonus`, default `0.32`) adds a small score bonus to resident experts to reduce SSD misses ([ADR-057](adr/ADR-057-v4-cache-aware-routing.md)). If you pass `--cache-bonus 0`, the engine selects the exact model.

## Kernels

All GPU kernels live in `src/kernels/` and compile through `src/kernels/engine.metal` into `engine.metallib`. Each model family keeps its own kernel headers so tuning one family cannot alter the numerical results of another:

- Shared and gpt-oss kernels: `calibrate.h`, `matvec.h`, `matmul.h`, `elementwise.h`, `norms.h`, `rope.h`, `attention.h`, `attention_prefill.h`, `routers.h`.
- DeepSeek-V4 kernels: `v4_linear.h`, `v4_ops.h`, `v4_attention.h`, `v4_matmul.h`, `v4_prompt.h`.
- Inkling-2-Mini kernels: `inkling2_ops.h`, `inkling2_attention.h`, `inkling2_attention_tiled.h`, `inkling2_attention_split.h`, `inkling2_experts.h`, `inkling2_matmul.h`, `inkling2_prompt.h`.
- Qwen 4 decode kernels (milestone 11, in progress): `qwen4_ops.h` (BF16 and FP8 products, norms, the gated residual, RoPE, the router, the n-gram gate, convolution steps), `qwen4_deltanet.h` (the Gated DeltaNet step), `qwen4_attention.h` (the indexer, its top-k and the sparse attention).
- GLM-5.3-Flash kernels: `glm5_next_params.h`, `glm5_next_common.h`, `glm5_next_ops.h`, `glm5_next_kda.h`, `glm5_next_dsa.h`.
- Gemma 4 kernels: `gemma4_params.h`, `gemma4_ops.h`, `gemma4_attention.h`.
- Mistral 5 kernels: `mistral5_params.h`, `mistral5_common.h`, `mistral5_ops.h`, `mistral5_gdp.h`, `mistral5_dsa.h`, `mistral5_matmul.h`, `mistral5_prompt.h`.

Decode uses custom matrix-vector kernels (bound by memory bandwidth) that decode MXFP4, NVFP4, MXFP8, and FP8 weights in registers without constant lookup tables ([ADR-022](adr/ADR-022-mxfp4-decode-without-a-table.md)). Prompt passes group tokens by selected expert ([ADR-030](adr/ADR-030-prefill-expert-groups.md)). They run tiled matrix multiplications and tiled attention on Metal 4 TensorOps (`matmul2d`, Apple GPU matrix units, see [ADR-028](adr/ADR-028-tensorops-matmul.md), [ADR-036](adr/ADR-036-tiled-prompt-attention.md), and [ADR-075](adr/ADR-075-inkling-2-mini-attention-on-the-matrix-units.md)).

When all experts fit in RAM for gpt-oss, the GPU builds expert tables itself. It then runs each decode token in a single command buffer with no CPU hand-off ([ADR-023](adr/ADR-023-resident-fast-path.md)). When experts stream from the SSD, the host encodes the next layer ahead behind a timeline gate while reader threads fetch missing experts ([ADR-021](adr/ADR-021-segment-hand-offs.md), [ADR-051](adr/ADR-051-v4-encode-ahead-and-awake-gpu.md)).

## Models and weight formats

MacInfer currently supports seven MoE model families. Each model family runs text generation only. Vision towers (image encoders) and speculative drafters (`mtp.*`, modules that draft extra tokens ahead) stay out of the repack ([ADR-041](adr/ADR-041-speculative-decoding-later.md), [ADR-046](adr/ADR-046-v4-expert-repack.md), [ADR-066](adr/ADR-066-inkling-2-mini-formats-and-reference.md), [ADR-096](adr/ADR-096-glm5-3-flash-architecture-and-gpu.md), [ADR-100](adr/ADR-100-gemma-4-repack-and-metal-runner.md), [ADR-103](adr/ADR-103-mistral5-nemochonk-architecture-and-gpu.md)).

| Model family | Checkpoint | Total / active params | Layers and experts | Official weight formats | Repack size |
| --- | --- | --- | --- | --- | --- |
| `gpt-oss` | `openai/gpt-oss-20b` | 20B / 3.6B | 24 layers, 32 routed (4 active) | Experts MXFP4, dense weights BF16 | 13.8 GB (3.6 GB fixed + 10.2 GB experts) |
| `deepseek-v4` | `deepseek-ai/DeepSeek-V4-Flash-0731` | 284B / 13B | 43 layers, 256 routed (6 active) + 1 shared | Experts FP4 E2M1 + E8M0, attention and shared FP8 E4M3 (128x128), embed and head BF16 | 156.0 GB (8.85 GB fixed + 147.17 GB experts) |
| `inkling-2-mini` | `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | 24 layers (layers 6 to 17 loop 3 times), 128 routed (8 active) | Layers 0 to 19 experts NVFP4, layers 20 to 23 experts MXFP8, dense BF16 | 18.9 GB (3.22 GB fixed + 15.70 GB experts) |
| `qwen4` | `Qwen/Qwen4-35B-A3B-FP8` | 35B / 3B | 40 layers, 128 routed (8 active) + 1 shared | FP8 E4M3 (128x128), dense BF16 | 58.5 GB |
| `glm5-next` | `zai-org/GLM-5.3-Flash` | 320B / 18B | 45 layers (3 dense + 42 MoE), 288 routed (8 active) + 1 shared | FP8 E4M3 (128x128), dense BF16 | 319.8 GB (15.23 GB fixed + 304.48 GB experts) |
| `gemma4` | `google/gemma-4-26B-A4B-it` | 25.2B / 3.8B | 30 layers (25 sliding window 1,024 + 5 global), 128 routed (8 active) + 1 dense | BF16 text weights (356 vision tensors dropped) | 50.5 GB (4.79 GB fixed + 45.68 GB experts) |
| `mistral5` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 95.2B / 6.7B | 72 sublayers (32 GDP + 8 Sparse MQA; 4 dense + 28 shortcut MoE), 512 routed (10 active) + 1 shared | Experts MXFP4, dense BF16 (vision and MTP dropped) | 57.9 GB (10.00 GB fixed + 47.92 GB experts) |
| `mistral5` | `mistralai/NemoChonk-Flash-422B-A24B-Preview` | 422B / 24B | 92 sublayers (40 GDP + 12 Sparse MQA; 4 dense + 36 shortcut MoE), 512 routed (10 active) + 1 shared | Experts MXFP4, dense BF16 (vision and MTP dropped) | 248.3 GB (32.71 GB fixed + 215.62 GB experts) |

## Model downloads

`macinfer pull <model>` downloads a model folder from Hugging Face, checks every file, and runs `macinfer-repack` ([ADR-087](adr/ADR-087-macinfer-pull.md)). `<model>` is a short name from the built-in catalog, or a repo id `owner/name[@revision]`. Each catalog entry pins the commit that MacInfer was tested with. A pull reads every file at one commit.

The pull reads `config.json` (or `params.json` for Mistral 5) first. If no supported family matches, the pull stops. It skips weight files that the safetensors index (`model.safetensors.index.json` or `consolidated.safetensors.index.json`) does not list, for example the copies for other engines in `gpt-oss-20b` and the drafter of `Inkling-2-Mini`. Before the first large file, it makes sure that the SSD has space for the download and the repack.

Each file downloads into `<name>.part`. After a break, the next pull continues at the end of the part file with an HTTP Range request. When the size and the checksum match the file list of the Hub, the file gets its final name. The checksum is the SHA-256 of a large file, or the git object id of a small file. The record `.macinfer-pull.json` keeps the checked files, so a second pull reads nothing. libcurl and CommonCrypto, both part of macOS, do the transfer and the checksums.

The folder of model folders is `--dir`, else `MACINFER_MODELS_DIR`, else `~/.macinfer/models`. `HF_TOKEN` gives a token for gated repos, and `HF_ENDPOINT` names a mirror of the Hub.

`macinfer models` shows the state, the size and the source of each model folder, and `macinfer rm <model>` deletes one after a question ([ADR-088](adr/ADR-088-model-folders-on-the-ssd.md)). A folder is `ready`, `not repacked`, `repack due` or `download stopped`. The repack is due when `config.json`, the index or a weight file that the index lists is newer than `macinfer/experts.json`. A stopped download leaves part files. The source is the repo and the commit in `.macinfer-pull.json`. rm takes only a folder name inside the models folder, and the folder must hold a file that only a model folder has.

## Toolchain

MacInfer builds with CMake 3.28+, Ninja, and Apple clang 21+ (C++23). CMake downloads all C++ dependencies at pinned versions into the build directory ([`cmake/dependencies.cmake`](../cmake/dependencies.cmake)): `metal-cpp`, `nlohmann/json`, `PCRE2` (with JIT enabled), `cpp-httplib`, and `GoogleTest`. To compile `src/kernels/engine.metal` into `engine.metallib`, install full Xcode 27 with the Metal Toolchain component (`xcrun -sdk macosx metal`). `cmake --install` installs `macinfer`, `macinfer-repack`, `engine.metallib`, and license notices. `find_metallib()` finds `engine.metallib` through `MACINFER_METALLIB`, next to the binary, under `../share/macinfer/`, or in the build folder. Python scripts under `tools/` and `bench/competitors/` use `uv` with `pyproject.toml`. The standard-library scripts (`format.py`, `run_host_tests.py`, and `fetch_test_data.py`) run with `python3`.

## Repository layout

The repository separates engine source code, tools, tests, benchmarks, and ADRs into top-level folders. CMake builds every source file under `src/` into `macinfer_engine`. Tests under `tests/` follow the same folder layout as `src/`.

- `cmake/`: third-party `FetchContent` pins, `metallib` build rule, sanitizer ignore list.
- `src/`: the `macinfer_engine` library and the `macinfer` CLI binary.
- `tools/`: `macinfer-repack`, `macinfer-golden`, `trace_sim/` placeholder, fixture generators, formatting and CI helpers, prompt generator, quality grader, and DeepSeek guess predictor fitter.
- `tests/`: GoogleTest suite mirrored by the `src/` folder, small synthetic fixtures in `tests/fixtures/`, and real-model reference files in `tests/data/`.
- `bench/`: microbenchmarks, full-model benchmarks, fixed prompts, competitor comparison scripts, and `day_one.sh`.
- `docs/`: this design document and numbered ADRs in `docs/adr/`.
- `models/`: local downloaded checkpoints and repacks (gitignored).

## Correctness and testing

MacInfer tests every layer of the stack bottom-up ([`tests/README.md`](../tests/README.md)):

1. Quantization decoders match `ml_dtypes` and NumPy bit for bit.
2. Tokenizers match Hugging Face `tokenizers` on 10,000 test strings per model family. Chat formats match each model's official Jinja template or reference encoder, including tools and thinking blocks.
3. Metal host wrappers and GPU kernels match the CPU reference in `src/cpu/` on synthetic tensors.
4. CPU and GPU runners match Hugging Face `transformers` (for gpt-oss and Inkling-2-Mini) or DeepSeek's reference `inference/model.py` (for DeepSeek-V4) on single layers and full models.
5. Streaming runs match resident runs bit for bit, down to one cache slot per layer for gpt-oss. Greedy decoding passes the multi-prompt golden gate, a stored set of exact reference tokens ([ADR-033](adr/ADR-033-greedy-gate.md)).

## Profiling and benchmarks

`src/profile/` records per-token GPU busy time, GPU idle time, kernel timestamps, CPU phase intervals, expert misses, and SSD bytes. `macinfer profile-report <profile.jsonl>` compares each term against the machine's RAM and SSD ceilings.

`bench/day_one.sh` captures a full baseline on a new Mac ([ADR-015](adr/ADR-015-day-one-kit.md)). `bench/competitors/compare.py` compares MacInfer against llama.cpp, MLX, and Ollama on fixed prompts (`bench/prompts/p32.txt`, `p1024.txt`, `p8192.txt`, see [ADR-035](adr/ADR-035-engine-comparison.md)). `bench/cache_hit_rate.cpp` replays recorded routing traces through the engine's exact cache policy in milliseconds.

`macinfer bench <model_dir>` does the same run on every Mac, also from a Homebrew install: `p1024.txt` as raw text, then 256 greedy tokens with no stop token. It prints both speeds, the Mac, the swap traffic and the expert cache, and one summary line to post. When the memory watch made the cache smaller, the line names the memory pressure ([ADR-086](adr/ADR-086-macinfer-bench.md)).

## Milestones and roadmap

Completed milestones:

- Milestones 0 to 2: build system, Metal 4 host layer, safetensors, CPU quantization decoders, PCRE2 JIT BPE tokenizer, repack tool, SSD and cache benchmarks.
- Milestones 3 to 7: gpt-oss-20b CPU reference, GPU runner, resident fast path, SSD expert streaming, prefetch tuning, TensorOps MXFP4 prompt passes, tiled attention, and engine comparisons.
- Milestones 8 and 9: DeepSeek-V4-Flash CPU reference, repack, GPU decode and prompt passes, chat format and tools, dynamic memory watch, cache-aware routing, guess predictor, prompt-state reuse, and `macinfer serve`.
- Milestone 10: Inkling-2-Mini CPU reference, NVFP4 and MXFP8 kernels, two-slot-size expert store, tiled prompt attention, split decode attention, dynamic memory watch, and `macinfer serve` support.

Open roadmap items:

- Let one server process switch between model families. All families share one server, but each process still serves the family of its first model folder.
- Publish prebuilt binary releases and a Homebrew formula on top of CMake `install()` and relocatable `engine.metallib` lookup.
- Explore speculative decoding (DSpark / MTP) on Macs with 48 GB or more RAM where expert reads are not SSD-bound ([ADR-063](adr/ADR-063-v4-dspark-acceptance.md)).
- Add newer 4-bit and 8-bit MoE model families such as DeepSeek-V4.1-Flash and Inkling-2-Small ([ADR-037](adr/ADR-037-target-models.md)).
- Milestone 11, in progress: Qwen 4, first Qwen4-35B-A3B in its official FP8 release. It has a CPU reference checked against transformers 5.26.0, a repack, and its own kernels and GPU runner. The runner reads prompts in passes, maps fixed weights with zero-copy Metal buffers, shares KV reads across GQA groups in sparse attention, and supports opt-in cache-aware routing (`--cache-bonus`) and guess predictors (`predictor.safetensors`). If RAM is short, it gives cache memory back. `chat`, `generate`, `chat-prompt` and `serve` run it. `serve` uses the shared server in `src/server/shared/`, with the Messages, Chat Completions and Responses APIs. `macinfer pull` takes the FP8 release and refuses a release in BF16, because MacInfer never quantizes weights. See [ADR-091](adr/ADR-091-qwen4-formats-reference-and-repack.md), [ADR-092](adr/ADR-092-qwen4-on-the-gpu.md), [ADR-093](adr/ADR-093-shared-code-for-new-families.md), [ADR-094](adr/ADR-094-qwen4-runner-after-a-failed-step.md), and [ADR-098](adr/ADR-098-profiler-optimizations-and-qwen4-routing.md).

## Measured facts

Each item below records a measured result or architectural decision from real hardware:

- gpt-oss-20b reads 3.708 GB per decode token (KV cache not counted), from the real tensor headers.
- On macOS 27, `MPPTensorOpsMatMul2d.h` lists the `matmul2d` type pairs. They include half with FP4 E2M1, half with FP8 E4M3 or E5M2, FP4 with FP4, and FP8 with FP8.
- The M1 Pro SSD gives 4.2 to 4.4 GB/s with expert-size random reads through the engine's reader, and 6.1 GB/s cold on `experts.bin`. See `bench/README.md` and [ADR-012](adr/ADR-012-routing-traces.md).
- On one M1 Pro core, the tokenizer encodes 47.1 MB/s of C++ code and 57.4 MB/s of English text. By comparison, tiktoken encodes 22.0 and 26.7 MB/s on the same text (see `bench/README.md`, [ADR-002](adr/ADR-002-pcre2-jit.md), and [ADR-003](adr/ADR-003-bpe-speed.md)).
- Per decode token, gpt-oss-20b reads 1.274 GB of attention weights, 1.271 GB of expert weights, and 1.158 GB for the output head. At position 131,072 the KV cache adds 3.224 GB, almost as much as the weights.
- Metal reports GPU start and end times on the `mach_absolute_time()` clock: each CPU commit time lands just before its GPU start time. On the M1 Pro, precise GPU timestamps separate two kernel dispatches in one encoder, but not two copy commands.
- The CPU runner matches `transformers` on the whole gpt-oss-20b model (worst cosine similarity 0.999999999859 over 160 tokens, same top token at every step, see [ADR-014](adr/ADR-014-full-model-check.md)). It gives the same greedy answer byte for byte on the M1 Pro and M5 Pro with `--date` fixed ([ADR-018](adr/ADR-018-fixed-prompt-date.md)).
- On the M1 Pro CPU runner, five changes raised `p32.txt` decode speed (with a 4 GB cache) from 6.5 to 11.4 tokens/s. Three of them are demand reads ahead of 4 prefetch guesses ([ADR-006](adr/ADR-006-prefetch-reads.md)), table-based NEON MXFP4 math ([ADR-007](adr/ADR-007-mxfp4-cpu-matvec.md)), and grouped BF16 products ([ADR-009](adr/ADR-009-group-bf16-products.md)). The other two are faster score halving ([ADR-012](adr/ADR-012-routing-traces.md)) and ready-first expert math ([ADR-013](adr/ADR-013-ready-experts-first.md)). Chunked prefill also cut `p1024.txt` time to first token from 100 s to 23 to 26 s ([ADR-016](adr/ADR-016-prefill-in-chunks.md)).
- On the M5 Pro, `bench_calibrate_ram` reads 287.8 GB/s from RAM (94% of Apple's 307 GB/s). That puts the gpt-oss-20b decode ceiling at 77.6 tokens/s ([ADR-001](adr/ADR-001-machine-baseline.md)).
- When all experts fit in RAM, the gpt-oss-20b GPU runner reaches 65.3 to 66.8 tokens/s on the M5 Pro. That is 84 to 86% of the measured limit (see [ADR-022](adr/ADR-022-mxfp4-decode-without-a-table.md) and [ADR-023](adr/ADR-023-resident-fast-path.md)). With `bench/competitors/compare.py`, MacInfer decoded 63.9 tokens/s at the official BF16 dense weights, as a median of 5 runs. That is 2.4% slower than MLX (65.5) and Ollama (65.6) ([ADR-035](adr/ADR-035-engine-comparison.md)).
- When gpt-oss-20b streams on the GPU, it gives bit-identical logits down to one slot per layer. During waits it reads at 10.9 to 11.5 GB/s, which is 84 to 89% of the M5 Pro's 13 GB/s cold SSD speed (see [ADR-024](adr/ADR-024-streaming-on-the-gpu.md)).
- Three changes accelerated gpt-oss-20b prefill on the M5 Pro: TensorOps MXFP4 matmuls with 32x128 tiles, tiled prompt attention per SIMD group, and 2,048-token prompt passes. Prefill reached 2,784 tokens/s on 1,024 tokens, 2,804 tokens/s on 2,048 tokens, and 2,179 tokens/s on 8,192 tokens ([ADR-036](adr/ADR-036-tiled-prompt-attention.md), [ADR-038](adr/ADR-038-matmul-tile.md), [ADR-039](adr/ADR-039-prompt-attention-per-simd-group.md), [ADR-040](adr/ADR-040-prompt-passes-of-2048.md)).
- DeepSeek-V4-Flash passes the single-layer and full-model CPU reference tests against DeepSeek's `inference/model.py` ([ADR-044](adr/ADR-044-v4-one-layer-gate.md), [ADR-045](adr/ADR-045-v4-whole-model-on-the-cpu.md)). Its repack is 147.17 GB of experts plus 8.85 GB of fixed weights ([ADR-046](adr/ADR-046-v4-expert-repack.md)).
- On the M5 Pro (24 GB), DeepSeek-V4-Flash GPU decode reached 7.65 to 7.75 tokens/s exact. It uses parallel kernels, prefetch, encode-ahead, one shared expert pool, and optimized decode attention ([ADR-047](adr/ADR-047-v4-decode-on-the-gpu.md) to [ADR-052](adr/ADR-052-v4-one-expert-pool.md), [ADR-058](adr/ADR-058-v4-attention-weights-once-per-step.md)). Cache-aware routing (`--cache-bonus 0.32`) reached 9.99 tokens/s on coding prompts and scored 99/100 against 98/100 exact on the quality test ([ADR-057](adr/ADR-057-v4-cache-aware-routing.md), [ADR-059](adr/ADR-059-v4-quality-test.md)). An optional 84 MB `predictor.safetensors` file with a ridge correction improves decode by 6.8 to 6.9% and cuts SSD reads by 17 to 20% ([ADR-064](adr/ADR-064-v4-guess-predictor.md)).
- DeepSeek-V4 prompt passes borrow work buffers from the expert cache. On the M5 Pro, they process a 2,048-token prompt in 10.4 s instead of about 5.5 minutes token by token ([ADR-053](adr/ADR-053-v4-prompt-passes.md), [ADR-054](adr/ADR-054-v4-pass-buffers-in-cache-slots.md)). Prompt-state reuse across server requests restores a 3,022-token conversation from SSD in 6.6 s instead of 23.3 s ([ADR-061](adr/ADR-061-v4-prompt-reuse-between-requests.md)).
- Inkling-2-Mini passes its CPU and GPU gates against `transformers` v5.24.1 ([ADR-066](adr/ADR-066-inkling-2-mini-formats-and-reference.md) to [ADR-069](adr/ADR-069-inkling-2-mini-decode-on-the-gpu.md)). It uses separate NVFP4 and MXFP8 slot pools, tiled prompt attention, and split decode attention. On the M5 Pro, it decodes 24.8 to 25.0 tokens/s with a fixed 6 GB cache ([ADR-076](adr/ADR-076-inkling-2-mini-two-slot-sizes.md)). With a fixed 8 GB cache, it decodes 19.0 tokens/s at 31.2K context ([ADR-079](adr/ADR-079-inkling-2-mini-split-decode-attention.md)) and processes a 1,024-token prompt in 2.09 s ([ADR-075](adr/ADR-075-inkling-2-mini-attention-on-the-matrix-units.md)).
- Inkling-2-Mini keeps its attention caches in bfloat16, halving global KV cache memory to 32 KiB per position and rolling state copies to 171.6 MB. On the M5 Pro with a fixed 8 GB cache, decode at 31.2K context reached 21.0 tokens/s instead of 19.3. `macinfer serve` defaults to 65,536 context, up to 262,144 on 24 GB (see [ADR-080](adr/ADR-080-inkling-2-mini-bfloat16-kv-cache.md)).
- DeepSeek-V4 keeps its window rings and compressed entries in bfloat16 (rolling state 17.0 MiB instead of 22.4 MiB). On the M5 Pro, decode attention takes 6.6 to 7.1 ms per token instead of 11.7 to 14.4 ms, and prompt attention drops by 15%. The exact quality test scores 99/100, and the full 1,048,576 context now loads on 24 GB ([ADR-082](adr/ADR-082-v4-bfloat16-kv-cache.md)).
- `macinfer serve` accepts the messages with the role `system` that Claude Code sends after the first user turn. Inkling-2-Mini keeps them in place, and DeepSeek-V4 adds their text to its system prompt. On the M5 Pro, Claude Code fixed a failing test with each model. A follow-up turn with Inkling-2-Mini read only 874 of 94,030 input tokens ([ADR-083](adr/ADR-083-serve-system-role-messages.md)).
- `macinfer serve` writes the definition of each tool that Claude Code loads with ToolSearch where the tool result refers to it. Inkling-2-Mini also adds the tool to its tool list. Both models then called a deferred tool on the M5 Pro ([ADR-084](adr/ADR-084-serve-tool-references.md)).
- `macinfer serve` leaves the billing block of Claude Code out of the system prompt, so a new conversation starts from the checkpoint after the system prompt. On the M5 Pro, the first answer of a new conversation came after 6.7 to 9.7 s instead of 21.1 s with Inkling-2-Mini. With DeepSeek-V4-Flash it came after 14.6 to 16.2 s instead of 93.2 s ([ADR-085](adr/ADR-085-serve-billing-block.md)).
- `macinfer serve` answers the OpenAI Chat Completions API too, with the reasoning in `reasoning_content`. An answer that a client sends back without its reasoning still finds the model's own tokens, by its text and the hash of the prompt before it. On the M5 Pro with Inkling-2-Mini and the official `openai` SDK, a tool round with a 14,545-token prompt got its first token after 20.6 s. The turn with the tool result reused 14,600 tokens, read 29, and got its first token after 0.59 s ([ADR-089](adr/ADR-089-serve-openai-chat-completions.md)).
- `macinfer serve` answers the OpenAI Responses API too, so Codex can use a local model. The reasoning item carries the model's reasoning in `encrypted_content`, so Codex sends it back. On the M5 Pro with Inkling-2-Mini, Codex 0.174.0 fixed and ran a Python file in 31.7 s. Its second and third turns read only 95 and 48 of about 12,000 prompt tokens ([ADR-090](adr/ADR-090-serve-openai-responses.md)).
- One server runs DeepSeek-V4, Inkling-2-Mini and Qwen 4, each through its own chat format, so Codex can use Qwen 4 too. On the M5 Pro, the old and new servers gave the same answers at the same speed: 26.2 to 27.5 tokens/s for Inkling-2-Mini, and 5.9 to 7.1 tokens/s for DeepSeek-V4 with the exact router. Codex 0.174.0 fixed and ran a Python file with Qwen 4 in 65 s ([ADR-095](adr/ADR-095-one-server-for-every-family.md)).
- `macinfer serve` takes `tool_choice: "required"` with one function tool, and the `tool_choice` of the Messages API, so the safety reviewer of fx gets its decision as a call. On the M5 Pro with Qwen 4, fx 0.0.20 ran a command after its reviewer cleared it in 11.5 s, and the turn with the tool result reused 6,261 of 6,293 prompt tokens ([ADR-089](adr/ADR-089-serve-openai-chat-completions.md#amended-on-2026-12-13-tool_choice-required-with-one-tool), [docs/coding-agents.md](coding-agents.md#fx-tested)).
- Gemma 4 26B-A4B matches Hugging Face `tokenizers` on 10,000 of 10,000 strings in 38 ms and matches `transformers` v5.24.1 on real sliding and global layers (cosine similarity 1.0, max row error `4.83e-6`, exact router picks). Its text-only BF16 repack drops 356 vision tensors and writes 45.68 GB of experts plus 4.79 GB of fixed weights verified byte for byte in 56.3 s ([ADR-099](adr/ADR-099-gemma-4-26b-a4b-target-and-reference.md), [ADR-100](adr/ADR-100-gemma-4-repack-and-metal-runner.md)).
- On the M5 Pro (24 GB), Gemma 4 26B-A4B uses encode-ahead, keep-awake pings, vectorized split-KV decode attention, parallel ranked down projection, and 512 MiB shrinkable cache blocks with `experts::CacheWatch` ([ADR-101](adr/ADR-101-gemma-4-serve.md), [ADR-102](adr/ADR-102-gemma-4-split-attention-and-memory-watch.md)). On a two-turn C++23 chat reaching 2,315 positions, Turn 1 reached 13.4 tokens/s (up from 7.2) and Turn 2 reached 9.2 tokens/s (up from 6.0). Wall time dropped from 5m 11s to 3m 19s, GPU busy dropped by 31% to 34.8 ms/token, and non-SSD GPU idle dropped 4.9x to 14.0 ms/token across 6 dynamic shrinks.
- Mistral 5 NemoChonk Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) repacks to 47.92 GB of MXFP4 routed experts (14,336 records) plus 10.00 GB of fixed BF16 weights (2,461 vision, MTP, and qscale tensors dropped). Byte-for-byte comparison completes in 55.9 s ([ADR-103](adr/ADR-103-mistral5-nemochonk-architecture-and-gpu.md), [ADR-104](adr/ADR-104-mistral5-prompt-passes-and-gpu-optimizations.md)). On synthetic fixtures, the Metal 4 runner matches the CPU reference within `3.58e-6` max logit error, with bit-exact streaming and snapshot restore. On the M5 Pro (24 GB, release `macinfer bench`), Nano reads a 1,016-token prompt in 7.31 s (139 tokens/s, up from 11 tokens/s) and decodes 256 greedy tokens at 16.5 tokens/s exact (up from 10.7 tokens/s). It holds 8.60 GB of fixed weights and state in GPU memory, runs an 8.32 GB expert cache at an 87.0% hit rate, and reaches 20.5 tokens/s decode (93.8% hit rate) with `--cache-bonus 0.08`.
