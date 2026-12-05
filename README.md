# MacInfer

MacInfer runs DeepSeek-V4-Flash, a model with 284B parameters and 156 GB of weights, on a MacBook Pro with 24 GB of RAM. It writes 7.7 tokens per second with the official weights ([ADR-056](docs/adr/ADR-056-v4-cache-gives-memory-back.md)).

MacInfer is an inference engine for mixture-of-experts language models on Apple silicon. A mixture-of-experts model splits each feed-forward layer into specialist subnetworks (experts) and activates only a few per token. MacInfer keeps hot experts in unified RAM (memory shared by the CPU and GPU) and streams cold experts from the SSD. It runs official 4-bit and 8-bit weights with no re-quantization (no conversion to a different number format).

Visit the [project page](https://macinfer.github.io/macinfer/) for an overview and Mac sizing calculator, or read [docs/design.md](docs/design.md) for the full architecture.

## Quick start

1. Install `macinfer` and `macinfer-repack` with Homebrew on an Apple silicon Mac (M2 or later, macOS 27.2 or later):

```bash
brew install macinfer/tap/macinfer
```

2. Get `Inkling-2-Mini` (about 20 GB) with `macinfer pull`. It downloads the model, compares each file with its checksum, and repacks it into `~/.macinfer/models/inkling-2-mini`:

```bash
macinfer pull inkling-2-mini
```

3. Start an interactive chat:

```bash
macinfer chat ~/.macinfer/models/inkling-2-mini
```

If you want `gpt-oss-20b` (about 14 GB) instead, run `macinfer pull gpt-oss-20b`. Then run one prompt with `generate`:

```bash
macinfer generate ~/.macinfer/models/gpt-oss-20b "Explain hash tables in three sentences."
```

If you want `DeepSeek-V4-Flash-0731` (about 167 GB, plus 156 GB for its repack), run `macinfer pull deepseek-v4-flash-0731`. Then run `macinfer chat ~/.macinfer/models/deepseek-v4-flash-0731`.

## Supported models

The table lists release-build speeds on an Apple M5 Pro (24 GB RAM, macOS 27.2.1, Xcode 27.3). Each model runs text generation only. In the table, decode is token generation, prefill is prompt processing, and cache bonus is an optional router score bonus for experts in RAM.

| Model | Params (total / active) | Formats | Repack | Commands | M5 Pro (24 GB) speed |
| --- | --- | --- | --- | --- | --- |
| `openai/gpt-oss-20b` | 20B / 3.6B | MXFP4, BF16 | 13.8 GB | `generate`, `info`, `plan` | 65 to 67 tok/s decode (in RAM), 2,179 to 2,804 tok/s prefill |
| `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | NVFP4, MXFP8, BF16 | 18.9 GB | `generate`, `chat`, `serve` | 24.8 to 25.0 tok/s decode (6 GB cache), 21.0 tok/s at 31.2K context, up to 262K context |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | 284B / 13B | FP4, FP8, BF16 | 156.0 GB | `generate`, `chat`, `serve` | 7.7 tok/s exact (about 10 tok/s with cache bonus), 10.4 s for 2K prompt, up to 1M context |

`gpt-oss-20b` runs on the GPU by default and also supports `--cpu` in `macinfer generate`. `Inkling-2-Mini` and `DeepSeek-V4-Flash-0731` run on the GPU with dynamic memory return when other apps need RAM. Pass `--help` to `macinfer` to list all commands and flags.

## Download models with `macinfer pull`

`macinfer pull` downloads a model from Hugging Face, checks every file, and repacks it. Each line below is one complete setup:

```bash
macinfer pull inkling-2-mini
macinfer pull gpt-oss-20b
macinfer pull deepseek-v4-flash-0731
```

Run `macinfer pull` without a model to list the short names. A Hugging Face repo id such as `thinkingmachines/Inkling-2-Mini` also works. Add `@<branch>`, `@<tag>` or `@<commit>` to pick a revision. A short name gets the commit that MacInfer was tested with. Pull refuses a repo whose `config.json` names a model family that MacInfer does not run.

The pull works in this order:

1. It puts the folder in `--dir`, else in `$MACINFER_MODELS_DIR`, else in `~/.macinfer/models`.
2. It skips weight files that MacInfer does not read. For `gpt-oss-20b`, it downloads 13.8 GB of the 41.3 GB repo.
3. It makes sure that the SSD has space for the download and the repack.
4. It compares the SHA-256 or git checksum of each file with the list of Hugging Face.
5. It runs `macinfer-repack`, then prints the command that starts the model.

If a download stops, run the same command again. Files that finished stay, and `.part` files continue where they stopped. A second pull of a complete folder reads nothing. Add `--verify` to read every file again. Add `--no-repack` to download only.

For a gated or private repo, accept its terms on its Hugging Face page and set `HF_TOKEN` to an access token. To use a mirror of Hugging Face, set `HF_ENDPOINT`, for example `HF_ENDPOINT=https://hf-mirror.com`.

`macinfer models` lists the folders in the models folder. For each folder it shows the state, the size on the SSD and the repo that the folder came from. A model folder holds the checkpoint and its repack, so it takes about twice the size of the checkpoint. To delete a folder, run `macinfer rm` with an id from that list:

```bash
macinfer models
macinfer rm gpt-oss-20b
```

`macinfer rm` asks before it deletes. In a script, add `--yes`. It deletes only folders inside the models folder, and only folders that hold a model ([ADR-088](docs/adr/ADR-088-model-folders-on-the-ssd.md)).

Release 0.2.0 does not have `macinfer rm` or these columns of `macinfer models`. Builds from the `main` branch have them.

## Benchmark your Mac

`macinfer bench` does the same work on every Mac: it reads a fixed prompt of 1,024 gpt-oss tokens, then writes 256 tokens with greedy sampling. It prints the prompt and decode speeds and one summary line. Close other apps and use the power adapter before you run it:

```bash
macinfer bench ~/.macinfer/models/inkling-2-mini
```

Post the summary line in the [benchmark results discussion](https://github.com/macinfer/macinfer/discussions/14), or use the "Benchmark result" issue form. That adds your Mac to the results. `--json` prints the same facts as one JSON object ([ADR-086](docs/adr/ADR-086-macinfer-bench.md)).

## Local API server

`macinfer serve` exposes the Anthropic Messages API (`POST /v1/messages`) and the OpenAI Chat Completions API (`POST /v1/chat/completions`) on `127.0.0.1:8740` for `Inkling-2-Mini` and `DeepSeek-V4-Flash-0731`. It supports tool use, thinking effort levels, stop sequences, and prompt-state reuse across turns in RAM and on SSD. The server binds only to `127.0.0.1` and rejects browser `Origin` headers and non-localhost `Host` headers.

Start the server with a repacked model folder:

```bash
macinfer serve ~/.macinfer/models/inkling-2-mini --api-key-file ~/.macinfer-key
```

If you omit `--api-key-file`, the server accepts requests without an API key. Point `curl` or any Anthropic SDK to `http://127.0.0.1:8740`:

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

Coding agents (apps that edit code and run tools with a language model) can use the server, for example Claude Code, Pi, OpenCode, Kilo Code, Zed and the DeepSeek Harness app. Read [docs/coding-agents.md](docs/coding-agents.md) for the setup of each one.

Desktop apps and scripts can manage the server through `/macinfer/v1/` routes (status, events, cancel, load, and unload). Read [ADR-062](docs/adr/ADR-062-macinfer-serve.md) for the control API specification.

Tools that speak only the OpenAI API use the base URL `http://127.0.0.1:8740/v1` and the key as a Bearer token. The answer gives the reasoning of the model in `reasoning_content`, as the DeepSeek API does. Set the effort with `reasoning_effort`, from `none` to `max`. The route has no images, no JSON output mode, no `logprobs` and no `n` above 1. For these, it answers 400. Read [ADR-089](docs/adr/ADR-089-serve-openai-chat-completions.md) for the details.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8740/v1", api_key="macinfer")
reply = client.chat.completions.create(
    model="inkling-2-mini",
    reasoning_effort="low",
    messages=[{"role": "user", "content": "Write a C++23 function that reverses a span."}],
)
print(reply.choices[0].message.content)
```

To check a running server with the official `openai` SDK, run `uv run tools/openai_check.py`.

## Memory and expert cache

The expert cache holds hot experts in unified RAM. When a token selects an expert outside RAM, MacInfer reads that expert from the SSD. If you omit `--cache-gb`, MacInfer starts from the working set that Metal recommends. It subtracts fixed weights, state buffers, and a safety margin (1 GiB for `gpt-oss`, 2 GiB for `DeepSeek-V4` and `Inkling-2-Mini`).

macOS shares unified RAM across all apps. During `DeepSeek-V4` and `Inkling-2-Mini` runs, MacInfer watches system swap and GPU memory waits. If macOS swaps and memory waits exceed 30%, MacInfer returns cache blocks (1.1 to 1.4 GB each) to macOS down to a two-block floor. Pass `--fixed-cache` to disable dynamic shrinking.

For `DeepSeek-V4`, `chat`, `generate`, and `serve` apply `--cache-bonus 0.32` during decode to favor experts already in RAM. That raises decode speed by up to 50% with different tokens than the exact router. Pass `--cache-bonus 0` for exact output ([ADR-057](docs/adr/ADR-057-v4-cache-aware-routing.md)).

## Requirements

MacInfer supports Apple silicon Macs from the M2 family onward ([ADR-081](docs/adr/ADR-081-supported-macs-m2-and-later.md)). CMake downloads `metal-cpp`, `nlohmann/json`, `PCRE2`, `cpp-httplib`, and `GoogleTest` automatically at configure time. The Metal 4 kernels use FP4 and FP8 TensorOps (Apple GPU matrix units) and require macOS 27 and Xcode 27.

- Mac: Apple silicon, M2 or later.
- macOS: 27 or later for Metal 4 GPU kernels (26.4 or later builds the C++ host code and CPU runner). The prebuilt Homebrew binary needs 27.2 or later, because we build the release with the macOS 27.2 SDK.
- Xcode: full Xcode 27 with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`).
- Build tools: Apple clang 21 or later, CMake 3.28 or later, Ninja (`brew install ninja`), and `uv`.

## Build, install, and test

Use `debug` for development and tests, `release` for daily runs and benchmarks, and `profile` for Instruments. If CMake finds no Metal compiler, it skips `src/kernels/` and builds the C++ targets only. Run the debug build and test suite from the repository root:

```bash
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

Tests that need optional real-model reference files in `tests/data/` or downloaded checkpoints in `models/` skip automatically. Read [tests/README.md](tests/README.md) to download the optional reference files from the GitHub Release.

To install `macinfer`, `macinfer-repack`, `engine.metallib`, and the license notices into a prefix such as `/usr/local`:

```bash
cmake --install build/release --prefix /usr/local
```

At runtime, MacInfer searches for `engine.metallib` in `$MACINFER_METALLIB`, next to the executable, in `../share/macinfer/engine.metallib`, and in the build folder.

## Documentation and license

Read [docs/design.md](docs/design.md) for the architecture, [docs/adr/](docs/adr/) for design decisions and benchmarks, and [bench/README.md](bench/README.md) for benchmark commands. Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request, and read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community rules. Report security issues privately as described in [SECURITY.md](SECURITY.md). MacInfer uses the [Apache License 2.0](LICENSE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists upstream ported code, test data, and build dependencies.
