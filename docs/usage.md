# MacInfer user guide

This guide explains the commands of MacInfer in detail. Read the [README](../README.md) first for the installation and a quick start. Run `macinfer --help` to list the commands, and `macinfer <command> --help` to list the options and examples of one command. A typo in a command or an option gets the closest name as a hint.

## Supported models

Each model runs text generation only. The speeds below are examples from one Mac: an Apple M5 Pro with 24 GB of RAM, macOS 27.2.1, Xcode 27.3, and a release build. Decode is token generation, and prefill is prompt processing. The cache bonus is an optional router score bonus for experts in RAM.

| Model | Params (total / active) | Formats | Repack | Commands | Example speed |
| --- | --- | --- | --- | --- | --- |
| `openai/gpt-oss-20b` | 20B / 3.6B | MXFP4, BF16 | 13.8 GB | `generate`, `plan` | 65 to 67 tok/s decode (in RAM), 2,179 to 2,804 tok/s prefill |
| `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | NVFP4, MXFP8, BF16 | 18.9 GB | `generate`, `chat`, `serve` | 24.8 to 25.0 tok/s decode (6 GB cache), 21.0 tok/s at 31.2K context, up to 262K context |
| `Qwen/Qwen4-35B-A3B-FP8` | 35B / 3B | FP8, BF16 | 58.5 GB | `generate`, `chat`, `serve` | 30.5 to 32.0 tok/s decode (10 GB cache), 25.2 tok/s on 6 GB cache with `--cache-bonus 0.32` (21.5 tok/s exact), 4.6 s (524 tok/s) for a 2.4K prompt |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | 284B / 13B | FP4, FP8, BF16 | 156.0 GB | `generate`, `chat`, `serve` | 7.7 tok/s exact (about 10 tok/s with cache bonus), 10.4 s for 2K prompt, up to 1M context |
| `zai-org/GLM-5.3-Flash` | 320B / 18B | FP8, BF16 | 319.8 GB | `generate`, `chat`, `serve` | 0.5 tok/s decode (2.2 GB cache, SSD-bound on 24 GB of RAM), 3.8 tok/s prefill for a 126-token prompt |
| `google/gemma-4-26B-A4B-it` | 25.2B / 3.8B | BF16 (text only) | 50.5 GB | `generate`, `chat`, `serve` | 9.2 to 13.4 tok/s decode (auto cache), 9.2 tok/s at 2.3K context with split-KV and dynamic memory return |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 95.2B / 6.7B | MXFP4, BF16 (text only) | 57.9 GB | `generate`, `chat`, `serve` | 16.5 tok/s exact decode (8.32 GB cache, 87.0% hit rate), 20.5 tok/s with `--cache-bonus 0.08`, 139 tok/s (7.31 s) prefill on a 1,016-token prompt, up to 1M context |
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` | 422B / 24B | MXFP4, BF16 (text only) | 248.3 GB | `generate`, `chat`, `serve` | Runs best on Macs with 64 GB or more of RAM, up to 1M context |

`gpt-oss-20b` runs on the GPU by default and also supports `--cpu` in `macinfer generate`. `Inkling-2-Mini`, `Qwen4-35B-A3B`, `DeepSeek-V4-Flash-0731`, `GLM-5.3-Flash`, `Gemma 4 26B-A4B`, and `Mistral 5` run on the GPU. If other apps need RAM, these six models give memory back. `Mistral 5 Flash` needs about 520 GB of free SSD space for the download and the repack, and runs best on Macs with 64 GB or more of RAM. `GLM-5.3-Flash` needs about 665 GB of free SSD space for the download and the repack. It runs faster on a Mac with more RAM, because more of its experts stay in the cache.

## Download models with `macinfer pull`

`macinfer pull` downloads a model from Hugging Face, checks every file, and repacks it. Each line below is one complete setup:

```bash
macinfer pull inkling-2-mini
macinfer pull gpt-oss-20b
macinfer pull deepseek-v4-flash-0731
macinfer pull qwen4-35b-a3b-fp8
macinfer pull glm-5.3-flash
macinfer pull gemma-4-26b-a4b-it
macinfer pull mistral-5-nano
macinfer pull mistral-5-flash
```

Run `macinfer pull` without a model on a terminal to open an interactive picker that shows which models fit your Mac RAM and free SSD space. In a pipe or with `MACINFER_NON_INTERACTIVE=1`, it lists the short names instead. A Hugging Face repo id such as `thinkingmachines/Inkling-2-Mini` also works. Add `@<branch>`, `@<tag>` or `@<commit>` to pick a revision. A short name gets the commit that MacInfer was tested with. Pull refuses a repo whose `config.json` or `params.json` names a model family that MacInfer does not run. It also refuses a Qwen 4 or GLM-5.3-Flash release in BF16. MacInfer runs these two models only from their FP8 releases, and it never quantizes weights.

The pull works in this order:

1. It puts the folder in `--dir`, else in `$MACINFER_MODELS_DIR`, else in `~/.macinfer/models`.
2. It skips weight files that MacInfer does not read. For `gpt-oss-20b`, it downloads 13.8 GB of the 41.3 GB repo.
3. It makes sure that the SSD has space for the download and the repack.
4. It compares the SHA-256 or git checksum of each file with the list of Hugging Face.
5. It runs `macinfer-repack`, then prints the command that starts the model.

If a download stops, run the same command again. Files that finished stay, and `.part` files continue where they stopped. A second pull of a complete folder reads nothing. Add `--verify` to read every file again. Add `--no-repack` to download only.

For a gated or private repo, accept its terms on its Hugging Face page and set `HF_TOKEN` to an access token. To use a mirror of Hugging Face, set `HF_ENDPOINT`, for example `HF_ENDPOINT=https://hf-mirror.com`.

## Manage model folders

`macinfer models` lists the folders in the models folder. For each folder it shows the state, the size on the SSD and the repo that the folder came from. A model folder holds the checkpoint and its repack, so it takes about twice the size of the checkpoint. To delete a folder, run `macinfer rm` with an id from that list:

```bash
macinfer models
macinfer rm gpt-oss-20b
```

`macinfer rm` asks before it deletes. In a script, add `--yes`. It deletes only folders inside the models folder, and only folders that hold a model ([ADR-088](adr/ADR-088-model-folders-on-the-ssd.md)).

To see one folder in detail, run `macinfer info` with the path of the folder. It shows the family, the longest context, the size, the source, the repack and the state of the folder. If the folder needs a step, such as a repack, `info` prints the command for it:

```bash
macinfer info ~/.macinfer/models/qwen4-35b-a3b-fp8
```

## Chat in the terminal

`macinfer chat` starts a conversation with a model by short name or folder path. Run `macinfer chat` with no model on a terminal to pick an installed model and a thinking mode. Each answer shows its speed and the positions that the conversation uses:

```bash
macinfer chat
macinfer chat qwen4-35b-a3b-fp8
```

The context is the number of positions for the whole conversation, 16,384 by default. A thinking model writes its reasoning before its answer, and the reasoning counts as new tokens. For Qwen 4, Inkling-2-Mini, GLM-5.3-Flash, Gemma 4, and Mistral 5, an answer can use every position that is left in the context. For DeepSeek-V4, an answer stops at 4,096 new tokens by default. If you set `--max-tokens`, each answer stops at that limit. If an answer stops at a limit, chat tells you what to do next: type "continue", start a new conversation with `/reset`, or start chat with a larger `--context`. A larger context uses more RAM.

## Benchmark your Mac

`macinfer bench` does the same work on every Mac: it reads a fixed prompt of 1,024 gpt-oss tokens, then writes 256 tokens with greedy sampling. It prints the prompt and decode speeds and one summary line. Close other apps and use the power adapter before you run it:

```bash
macinfer bench ~/.macinfer/models/inkling-2-mini
```

Post the summary line in the [benchmark results discussion](https://github.com/macinfer/macinfer/discussions/14), or use the "Benchmark result" issue form. That adds your Mac to the results. `--json` prints the same facts as one JSON object ([ADR-086](adr/ADR-086-macinfer-bench.md)).

## Local API server

`macinfer serve` exposes three APIs on `127.0.0.1:8740`: the Anthropic Messages API (`POST /v1/messages`), the OpenAI Chat Completions API (`POST /v1/chat/completions`), and the OpenAI Responses API (`POST /v1/responses`). It serves each model family that MacInfer runs with these APIs: `DeepSeek-V4-Flash-0731`, `Inkling-2-Mini`, `Qwen4-35B-A3B`, `GLM-5.3-Flash`, `Gemma 4 26B-A4B`, and `Mistral 5`. It supports tool use, thinking effort levels, stop sequences, and prompt-state reuse across turns in RAM and on SSD. The server binds only to `127.0.0.1` and rejects browser `Origin` headers and non-localhost `Host` headers.

### The API key

The API key is a password that you choose. MacInfer does not create it, and no account or service gives it to you. The server compares the key of each request with the first line of the file that `--api-key-file` names. The key comes from a file, because every user of the Mac can read the arguments of a running process.

To make a random key in a file that only your user can read:

```bash
openssl rand -hex 32 > ~/.macinfer-key
chmod 600 ~/.macinfer-key
```

Clients send the key in the `x-api-key` header or as a Bearer token. If you start the server without `--api-key-file`, it accepts every request, with any key or with no key. The server listens only on `127.0.0.1`, so other computers cannot connect to it in either case.

### Start the server

Run `macinfer serve` with no arguments on a terminal to pick an installed model, recover from a busy port, and print or copy setup instructions for a coding agent. You can also pass a short model name or folder path directly:

```bash
macinfer serve
macinfer serve inkling-2-mini --api-key-file ~/.macinfer-key
```

Point `curl` or any Anthropic SDK to `http://127.0.0.1:8740`:

```bash
curl http://127.0.0.1:8740/v1/messages \
  -H "content-type: application/json" \
  -H "x-api-key: $(head -n 1 ~/.macinfer-key)" \
  -d '{
    "model": "inkling-2-mini",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Explain hash tables in three sentences."}]
  }'
```

Coding agents (apps that edit code and run tools with a language model) can use the server. Examples are Claude Code, fx, Pi, OpenCode, Kilo Code, Zed, and the DeepSeek Harness app. Read [coding-agents.md](coding-agents.md) for the setup of each one.

Desktop apps and scripts can manage the server through `/macinfer/v1/` routes (status, events, cancel, load, and unload). Read [ADR-062](adr/ADR-062-macinfer-serve.md) for the control API specification.

### OpenAI clients

Tools that speak only the OpenAI API use the base URL `http://127.0.0.1:8740/v1` and the key as a Bearer token. The answer gives the reasoning of the model in `reasoning_content`, as the DeepSeek API does. Set the effort with `reasoning_effort`, from `none` to `max`. The route has no images, no JSON output mode, no `logprobs` and no `n` above 1. For these, it answers 400. `tool_choice` takes `auto`, `none`, a named function, or `required` when the request has exactly one function tool. Read [ADR-089](adr/ADR-089-serve-openai-chat-completions.md) for the details.

Newer OpenAI tools, Codex among them, use the Responses API (`POST /v1/responses`) at the same base URL. The server keeps no responses, so the client must send the whole conversation in `input` each time, as Codex does with `store: false`. A request with `previous_response_id` gets 400. The answer has a `reasoning` item with the reasoning of the model, then a `message` item and one `function_call` item for each call. Set the effort with `reasoning.effort`. Read [ADR-090](adr/ADR-090-serve-openai-responses.md) for the details.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8740/v1", api_key="macinfer")
reply = client.chat.completions.create(
    model="inkling-2-mini",
    reasoning_effort="low",
    messages=[{"role": "user", "content": "Explain hash tables in three sentences."}],
)
print(reply.choices[0].message.content)
```

The example uses the key `macinfer`, which works for a server without `--api-key-file`. To check a running server with the official `openai` SDK, run `uv run tools/openai_check.py`.

## Memory and expert cache

The expert cache holds hot experts in unified RAM. When a token selects an expert outside RAM, MacInfer reads that expert from the SSD. If you omit `--cache-gb`, MacInfer starts from the working set that Metal recommends. It subtracts fixed weights, state buffers, and a safety margin (1 GiB for `gpt-oss`, 2 GiB for `DeepSeek-V4`, `Inkling-2-Mini`, `Qwen 4`, `GLM-5.3-Flash`, `Gemma 4`, and `Mistral 5`).

macOS shares unified RAM across all apps. During `DeepSeek-V4`, `Inkling-2-Mini`, `Qwen 4`, `GLM-5.3-Flash`, `Gemma 4`, and `Mistral 5` runs, MacInfer watches system swap and GPU memory waits. If macOS swaps and memory waits exceed 30%, MacInfer returns cache blocks (512 MiB to 1.4 GB each) to macOS down to a two-block floor. Pass `--fixed-cache` to disable dynamic shrinking.

For `DeepSeek-V4`, `chat`, `generate`, and `serve` apply `--cache-bonus 0.32` during decode to favor experts already in RAM. That raises decode speed by up to 50% with different tokens than the exact router. Pass `--cache-bonus 0` for exact output ([ADR-057](adr/ADR-057-v4-cache-aware-routing.md)). `Qwen 4` and `Mistral 5` default to `--cache-bonus 0` for exact routing, and accept an explicit bonus such as `--cache-bonus 0.32` on Qwen 4 or `--cache-bonus 0.08` on Mistral 5 Nano ([ADR-098](adr/ADR-098-profiler-optimizations-and-qwen4-routing.md), [ADR-104](adr/ADR-104-mistral5-prompt-passes-and-gpu-optimizations.md)).

## Build from source

MacInfer supports Apple silicon Macs from the M2 family onward ([ADR-081](adr/ADR-081-supported-macs-m2-and-later.md)). CMake downloads `metal-cpp`, `nlohmann/json`, `PCRE2`, `cpp-httplib`, and `GoogleTest` automatically at configure time. The Metal 4 kernels use FP4 and FP8 TensorOps (Apple GPU matrix units) and require macOS 27 and Xcode 27.

- Mac: Apple silicon, M2 or later.
- macOS: 27 or later for Metal 4 GPU kernels (26.4 or later builds the C++ host code and CPU runner). The prebuilt Homebrew binary needs 27.2 or later, because the release is built with the macOS 27.2 SDK.
- Xcode: full Xcode 27 with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`).
- Build tools: Apple clang 21 or later, CMake 3.28 or later, Ninja (`brew install ninja`), and `uv`.

Use `debug` for development and tests, `release` for daily runs and benchmarks, and `profile` for Instruments. If CMake finds no Metal compiler, it skips `src/kernels/` and builds the C++ targets only, and `cmake --install` stops with an error. If CMake prints "no Metal compiler found" while the Metal Toolchain is installed, run `xcrun --kill-cache` and configure again. A stale entry in the lookup cache of `xcrun` causes this. [CONTRIBUTING.md](../CONTRIBUTING.md) lists the build and test commands. Read [tests/README.md](../tests/README.md) to download the optional reference files for the real-model tests.

To install `macinfer`, `macinfer-repack`, `engine.metallib`, and the license notices into a prefix such as `/usr/local`:

```bash
cmake --build --preset release
cmake --install build/release --prefix /usr/local
```

At runtime, MacInfer searches for `engine.metallib` in `$MACINFER_METALLIB`, next to the executable, in `../share/macinfer/engine.metallib`, and in the build folder.
