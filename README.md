# MacInfer

MacInfer is a C++23 and Metal 4 inference engine for mixture-of-experts language models on Apple silicon. A mixture-of-experts model splits each feed-forward layer into specialist subnetworks (experts) and activates only a few per token. MacInfer keeps the fixed weights (all weights outside routed experts) and the hot experts in unified RAM, and it streams the cold experts from the SSD. It runs official 4-bit and 8-bit model weights as published, with no re-quantization (no conversion to a different numeric format).

Read [docs/design.md](docs/design.md) for the architecture and [docs/adr/](docs/adr/) for the design decisions and benchmarks.

## Supported models

The numbers below come from release builds on an Apple M5 Pro (24 GB RAM, macOS 27.2.1, Xcode 27.3). Each model runs text generation only. In the table, decode is token generation, prefill is prompt processing, and cache bonus is an optional router score bonus for resident experts (see [Expert cache and memory management](#expert-cache-and-memory-management)).

| Model | Total / active params | Official formats | Repack size | Commands | Measured M5 Pro (24 GB) speed |
| --- | --- | --- | --- | --- | --- |
| `openai/gpt-oss-20b` | 20B / 3.6B | MXFP4 experts, BF16 dense | 13.8 GB | `generate`, `info`, `plan` | 65 to 67 tok/s decode (in RAM), 2,179 to 2,804 tok/s prefill |
| `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | NVFP4 + MXFP8 experts, BF16 dense | 18.9 GB | `generate`, `chat`, `serve` | 24.8 to 25.0 tok/s decode (6 GB cache), 21.0 tok/s at 31.2K context, up to 262K context on 24 GB |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | 284B / 13B | FP4 E2M1 experts, FP8 attention, BF16 embed and head | 156.0 GB | `generate`, `chat`, `serve` | 7.7 tok/s decode exact (about 10 tok/s with cache bonus), 10.4 s for 2,048-token prompt, up to 1M context on 24 GB |

Notes on model capabilities:

- `gpt-oss-20b` runs on the GPU by default and also supports `--cpu` in `macinfer generate` when no Metal compiler is present.
- `Inkling-2-Mini` and `DeepSeek-V4-Flash-0731` run on the GPU in the CLI with dynamic memory return when other apps need RAM (their CPU implementations exist for tests only).
- `macinfer-repack` writes `<model_dir>/macinfer/` next to the downloaded checkpoint and keeps every weight value unchanged.

## Quick start

1. Install the prerequisites listed in [Requirements](#requirements) (`cmake`, `ninja`, `uv`, and full Xcode 27 with the Metal Toolchain).
2. Build the release binaries from the repository root:

```bash
cmake --preset release
cmake --build --preset release
```

3. Download `Inkling-2-Mini` (about 20 GB) from Hugging Face into `models/`:

```bash
uvx --from huggingface_hub hf download thinkingmachines/Inkling-2-Mini --local-dir models/inkling-2-mini
```

To try `gpt-oss-20b` (about 14 GB) instead, download `openai/gpt-oss-20b` into `models/gpt-oss-20b`. For `DeepSeek-V4-Flash-0731` (about 167 GB), download `deepseek-ai/DeepSeek-V4-Flash-0731` into `models/deepseek-v4-flash-0731`.

4. Make sure that your SSD has enough free space for both the checkpoint and the repack. Then run `macinfer-repack` to group routed experts (per-token specialist weights) into page-aligned SSD records and compare every byte against the checkpoint:

```bash
build/release/tools/repack/macinfer-repack models/inkling-2-mini
```

5. Start an interactive chat with `Inkling-2-Mini`:

```bash
build/release/src/cli/macinfer chat models/inkling-2-mini
```

If you downloaded and repacked `models/gpt-oss-20b` instead, run one prompt with `generate`:

```bash
build/release/src/cli/macinfer generate models/gpt-oss-20b "Explain hash tables in three sentences."
```

## Requirements

MacInfer runs on Apple silicon Macs from the M2 family onward. CMake downloads `metal-cpp`, `nlohmann/json`, `PCRE2`, `cpp-httplib`, and `GoogleTest` at pinned versions when CMake configures the build (see [cmake/dependencies.cmake](cmake/dependencies.cmake)). macOS 26.4 builds the C++ host code and CPU runner, while the Metal 4 kernels for all three models use FP4 and FP8 TensorOps (Apple GPU matrix units) and require macOS 27 and Xcode 27.

| Tool | Version | Note |
| --- | --- | --- |
| Mac | Apple silicon, M2 or later | See [ADR-081](docs/adr/ADR-081-supported-macs-m2-and-later.md). Newer chip features run only behind runtime feature tests. |
| macOS | 26.4 or later (27 for GPU kernels) | FP4 and FP8 TensorOps kernels need macOS 27. |
| C++ compiler | Apple clang 21 or later | From the Command Line Tools or Xcode. |
| Xcode | 27, full install + Metal Toolchain | Install Xcode 27 and run `xcodebuild -downloadComponent MetalToolchain` to compile `src/kernels/`. Without it, CMake builds the C++ host code and CPU runner only. |
| CMake | 3.28 or later | |
| Ninja | any | `brew install ninja` |
| uv | any | For Python scripts under `tools/` and `bench/` that use NumPy or PyTorch. |

## Build and test

Use the `debug` preset for development and tests, and use `release` for benchmarks or daily runs. If CMake finds no Metal compiler, it prints a status message and skips `src/kernels/`. Tests that require real-model reference files in `tests/data/` or downloaded checkpoints in `models/` skip automatically and report what is absent (see [tests/README.md](tests/README.md) for how to provide each file).

```bash
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

| Preset | Use |
| --- | --- |
| `debug` | Daily development. Enables AddressSanitizer, UndefinedBehaviorSanitizer, and `-Werror`. |
| `release` | Optimized build for running models and benchmarks. |
| `profile` | Optimized build with debug symbols for Instruments. |

To install `macinfer`, `macinfer-repack`, `engine.metallib`, and the license notices into a prefix (for example `/usr/local` or a staging folder):

```bash
cmake --install build/release --prefix /usr/local
```

At runtime, MacInfer looks for `engine.metallib` in `$MACINFER_METALLIB`, next to the executable, in `../share/macinfer/engine.metallib`, and finally in the build directory.

## Programs

All compiled binaries build under `build/<preset>/`. Pass `--help` to `macinfer` to see every flag and default value. Use the release preset when you run models or benchmarks.

| Program | What it does |
| --- | --- |
| `src/cli/macinfer device` | Prints GPU name, core count, unified memory limits, and Metal 4 support |
| `src/cli/macinfer info <model_dir>` | Prints model summary, bytes read per decode token, decode speed ceiling, and repack state (gpt-oss only) |
| `src/cli/macinfer tokenize <model_dir> <text>` | Prints token IDs for a text string |
| `src/cli/macinfer detokenize <model_dir> <id>...` | Decodes token IDs back to text |
| `src/cli/macinfer chat-prompt <model_dir> <text>` | Renders one user message in the model chat format (harmony, DeepSeek-V4, or Inkling-2-Mini) |
| `src/cli/macinfer generate <model_dir> <prompt>` | Generates one streamed answer with speed statistics. Finds the model family (gpt-oss, DeepSeek-V4, or Inkling-2-Mini) from `config.json`. Pass `--help` for all flags |
| `src/cli/macinfer chat <model_dir>` | Runs a multi-turn chat with DeepSeek-V4 or Inkling-2-Mini and keeps conversation state between turns |
| `src/cli/macinfer serve [<model_dir>]` | Serves DeepSeek-V4 or Inkling-2-Mini over the Anthropic Messages API on `127.0.0.1`, plus a local control API. See [Server](#server) |
| `src/cli/macinfer models [--dir <models_dir>] [--json]` | Lists served model families and local model folders in `--dir` or `$MACINFER_MODELS_DIR` with family, repack state, and max context |
| `src/cli/macinfer profile-report <profile.jsonl>` | Compares each timed component of a token against RAM and SSD ceilings |
| `src/cli/macinfer plan <model_dir>` | Prints every kernel step, weight byte count, and memory estimate for one decode token (gpt-oss only) |
| `tools/repack/macinfer-repack <model_dir>` | Writes `experts.bin`, `experts.json`, and `fixed.safetensors` for gpt-oss, DeepSeek-V4, or Inkling-2-Mini, then compares every byte against the checkpoint |
| `bench/day_one.sh [--quick]` | Captures a full baseline on a new Mac into one folder with a summary |
| `bench/bench_calibrate_ram` | Measures the GPU read bandwidth from unified RAM on this Mac |
| `bench/bench_ssd_read <file> [--cold]` | Measures SSD bandwidth through the engine reader. `--cold` drops the file from the macOS cache first |
| `bench/bench_file_cache [--drop] <file>...` | Reports how much of each file sits in the macOS page cache and can drop it |
| `bench/bench_cache_hit_rate` | Replays routing traces through the engine cache policy and prefetch rules |
| `bench/bench_tokenizer <tokenizer.json> --set <name> <file>...` | Measures single-thread tokenizer encode speed |

## Expert cache and memory management

The expert cache holds routed experts in RAM. When a token selects an expert that is not in RAM (a cache miss), the engine reads that expert record from the SSD. Use `--cache-gb` to set an explicit cache size.

If you omit `--cache-gb`, the engine calculates the cache size at startup:

1. It starts from `recommendedMaxWorkingSetSize`, the GPU memory budget that Metal recommends for the Mac.
2. For `gpt-oss`, it subtracts the fixed weights, the KV cache (stored attention keys and values), runner work buffers, and a 1 GiB margin, and caps the result at the total expert size.
3. For DeepSeek-V4 and Inkling-2-Mini, it subtracts the fixed weights, the state buffers, and a 2 GiB margin. In `macinfer serve`, Inkling-2-Mini also reserves RAM for rolling state checkpoints and one parked conversation.

macOS shares unified RAM across all apps. If the expert cache is too large, macOS swaps other memory to the SSD that holds the experts. That slows generation instead of making it faster.

For DeepSeek-V4 and Inkling-2-Mini, the engine locks its buffers in RAM at startup and monitors memory pressure as it runs. If macOS swaps and the GPU stalls on memory for more than 30% of its time, the cache returns one block to macOS. Each block is about 1.4 GB for DeepSeek-V4 and 1.1 GB for Inkling-2-Mini, and the engine keeps at least two blocks. Pass `--fixed-cache` to disable dynamic shrinking. See [ADR-056](docs/adr/ADR-056-v4-cache-gives-memory-back.md), [ADR-072](docs/adr/ADR-072-inkling-2-mini-cache-gives-memory-back.md), and [ADR-078](docs/adr/ADR-078-inkling-2-mini-memory-watch-in-prompt-passes.md).

For DeepSeek-V4, `chat`, `generate`, and `serve` apply a default cache-aware routing bonus (`--cache-bonus 0.32`) during decode that favors experts already in RAM. That increases decode speed by up to 50% with different output tokens than the exact router. Pass `--cache-bonus 0` for the exact model ([ADR-057](docs/adr/ADR-057-v4-cache-aware-routing.md)).

If macOS swaps during a `gpt-oss-20b` run on a 16 GB Mac, pass a smaller `--cache-gb` (for example `--cache-gb 4`). Run `sysctl vm.swapusage` before and during a run to inspect swap usage.

## Server

`macinfer serve` exposes the Anthropic Messages API (`POST /v1/messages`) for DeepSeek-V4 and Inkling-2-Mini on `127.0.0.1` (port `8740` by default). It accepts tools, thinking mode with effort levels, `stop_sequences`, `temperature`, `top_p`, and `max_tokens`.

Start the server with a repacked model folder:

```bash
build/release/src/cli/macinfer serve models/inkling-2-mini --api-key-file ~/.macinfer-key
```

If you omit `--api-key-file`, the server requires no API key. When you pass `--api-key-file`, MacInfer reads the key from the first line and accepts it through `x-api-key` or `Authorization: Bearer <key>`.

Test the running server with `curl` or any Anthropic SDK by pointing its base URL to `http://127.0.0.1:8740`:

```bash
curl http://127.0.0.1:8740/v1/messages \
  -H "content-type: application/json" \
  -H "x-api-key: $(head -n 1 ~/.macinfer-key)" \
  -d '{
    "model": "inkling-2-mini",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Write a C++23 function that reverses a span."}]
  }'
```

Key server behaviors:

- Prompt-state reuse: clients resend full conversation history on each turn. The server keeps rolling checkpoints and one parked conversation (`--park-mb`) in RAM, and saves older conversations to SSD (`--slot-gb`, `--slot-dir`, default `~/Library/Caches/macinfer/slots`). Reused prompt tokens appear in `cache_read_input_tokens` ([ADR-061](docs/adr/ADR-061-v4-prompt-reuse-between-requests.md)).
- One model family per process: the model folder selects either the DeepSeek-V4 server or the Inkling-2-Mini server. If you start `macinfer serve` with no folder, it starts an unloaded DeepSeek-V4 server that loads DeepSeek-V4 models only ([ADR-077](docs/adr/ADR-077-inkling-2-mini-serve.md)).
- Local-only security: the server binds only to `127.0.0.1`, rejects requests with a browser `Origin` header, and rejects non-localhost `Host` headers. The server does not support OpenAI Chat Completions (`/v1/chat/completions`) yet.

A desktop app or process manager can control the server through `/macinfer/v1/` with the same API key if you set one. Pass `--exit-with-stdin` so the server exits when its parent closes stdin ([ADR-062](docs/adr/ADR-062-macinfer-serve.md)). `GET /macinfer/v1/events` uses Server-Sent Events (one-way HTTP event streams):

| Method and path | What it does |
| --- | --- |
| `GET /health` | Returns `{"status":"ok"}` |
| `GET /v1/models` | Lists the currently loaded model, or an empty list when unloaded |
| `GET /macinfer/v1/status` | Returns JSON state (`loading`, `ready`, `reading-prompt`, `generating`, `unloading`, `unloaded`), active model metadata, token speed, queue, context usage, expert cache, and routing stats |
| `GET /macinfer/v1/capabilities` | Lists the active family and all served model families with thinking defaults, effort values, and default context |
| `GET /macinfer/v1/events` | Streams the status object as Server-Sent Events on every state change |
| `POST /macinfer/v1/cancel` | Cancels the running request, or the request named in `{"message_id": "..."}` |
| `POST /macinfer/v1/model` | Loads a model of the active family asynchronously (`{"path": ..., "cache_gb": ..., "cache_bonus": ..., "context": ...}`) and returns HTTP 202. For Inkling-2-Mini, `cache_bonus` must be `0` or omitted |
| `DELETE /macinfer/v1/model` | Saves active conversations to SSD, unloads the model, and returns its RAM to macOS |

## Expert guess predictor (DeepSeek-V4)

While the GPU runs one layer, MacInfer prefetches likely experts for the next layer. For DeepSeek-V4, an optional 84 MB file named `predictor.safetensors` inside the repack folder improves prefetch accuracy and cuts SSD reads by 17 to 20% ([ADR-064](docs/adr/ADR-064-v4-guess-predictor.md)). If the file is absent, MacInfer falls back to each layer's own router.

To fit `predictor.safetensors`, stop all other model processes first. Next, record router inputs on 16 chat prompts (about 15 minutes and 4 GB of temporary disk space). Then run the fitting script:

```bash
build/release/bench/bench_v4_dspark record models/deepseek-v4-flash-0731 /tmp/guess-record --ffn-inputs
uv run tools/guess_predictor.py /tmp/guess-record models/deepseek-v4-flash-0731/macinfer
rm -rf /tmp/guess-record
```

## Python tools

Standard-library helper scripts (`tools/format.py`, `tools/run_host_tests.py`, and `tools/fetch_test_data.py`) run directly with `python3`. Other scripts under `tools/` and `bench/` use `uv` for NumPy, `safetensors`, `ml_dtypes`, `tokenizers`, and `transformers` without PyTorch. Scripts that run full PyTorch reference models under `tools/fixtures/` use the optional `fixtures` group (`uv run --group fixtures ...`).

```bash
uv sync
```

## Repository layout

The engine compiles into one static library, `macinfer_engine`, under `src/`. Tests under `tests/` mirror the folders of `src/`. Tools under `tools/` include `macinfer-repack`, fixture scripts, quality graders, and `dspark.py` for the DSpark drafter (the speculative multi-token module of DeepSeek-V4).

```text
cmake/            FetchContent pins, metallib build rule, sanitizer ignore list
src/
  core/           errors, logging, tensor types, file I/O, safetensors, CPU decoders, chip specs
  metal/          Metal 4 device, timeline command queue, residency sets, pipeline cache, timestamps
  cpu/            NEON and Accelerate CPU math used as the reference before GPU kernels
  kernels/        engine.metal and Metal kernel headers for gpt-oss, DeepSeek-V4, and Inkling-2-Mini
  experts/        repack format, expert table, cache policy, slot pool, SSD reader, prefetch, memory watch
  model/          fixed-weight loader, KV cache, family detection, gpt_oss/, deepseek_v4/, and inkling2/
  tokenizer/      PCRE2 JIT pre-split, byte-level BPE, streaming UTF-8 decoder, chat formats, output parsers
  sampler/        greedy, temperature, and top-p sampling
  generate/       token loop, sessions, multi-turn conversations, prefix checkpoints, SSD state slots
  server/         macinfer serve: Anthropic Messages API, control API, DeepSeek-V4 and Inkling-2-Mini hosts
  profile/        per-token profile rows and profile-report
  cli/            the macinfer CLI program
tools/
  repack/         macinfer-repack CLI program
  golden/         macinfer-golden greedy-gate generator
  fixtures/       Python scripts that generate test reference data
  trace_sim/      placeholder for the C++ trace simulator in bench/cache_hit_rate.cpp
  fetch_test_data.py  downloads and compares optional real-model reference files for tests/data/
  format.py       formats or inspects C++ files with clang-format
  run_host_tests.py   runs non-GPU ctest suites for CI environments without a Metal 4 GPU
  make_prompts.py generates the fixed benchmark prompts
  quality.py      generates and grades the 100-question quality test
  dspark.py       evaluates DSpark drafter acceptance rates
  guess_predictor.py  fits DeepSeek-V4 predictor.safetensors from recorded router inputs
tests/            GoogleTest suites mirroring src/, plus fixtures/ and data/
bench/            benchmark programs, fixed prompts, competitor scripts, and baseline results
docs/             design.md and numbered ADRs in docs/adr/
models/           local downloaded checkpoints and repacks (gitignored)
```

## Contributing, security, and license

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request. Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations, and report security vulnerabilities privately as described in [SECURITY.md](SECURITY.md). MacInfer uses the [Apache License 2.0](LICENSE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists upstream ported code, model-derived test data, and build dependencies with their licenses.
