<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 license"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 or later">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Sponsor"></a>
</p>

MacInfer runs large open language models on your Mac. It needs no cloud service and no account, and your prompts stay on your computer.

MacInfer is made for mixture-of-experts models. Such a model splits its knowledge into many small parts, called experts. For each token (a word or a part of a word), it uses only a few experts. MacInfer keeps the experts that the model uses most in RAM. If the model needs another expert, MacInfer reads it from the SSD. So your Mac can run a model that is much larger than its memory.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B explains mixture-of-experts models, then rewrites its NumPy code in PyTorch. It runs in real time on a Mac with an M5 Pro and 24 GB of RAM. The first answer starts with an empty expert cache at 10 tokens per second, and the second reaches 17.

## Get started

You need a Mac with Apple silicon, M2 or later, and macOS 27.2 or later.

1. Install MacInfer with Homebrew:

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Download Qwen4-35B-A3B. The command checks each file and prepares the model for MacInfer. You need about 120 GB of free SSD space:

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Start a chat:

   ```bash
   macinfer chat ~/.macinfer/models/qwen4-35b-a3b-fp8
   ```

To try another model, change the name. For example, `macinfer pull inkling-2-mini` gets a smaller model of about 20 GB. To list the model names, run `macinfer pull` without a name.

## Why MacInfer

You pay nothing per token, and your prompts never leave your computer.

- Large models on ordinary Macs. A MacBook Pro with 24 GB of RAM runs DeepSeek-V4-Flash, a 156 GB model, at 7.7 tokens per second.
- The official weights, unchanged. MacInfer runs the files that the model makers publish, without conversion to a smaller number format.
- Your data stays on your Mac. You need no account, the local server accepts connections only from your Mac, and MacInfer sends no telemetry. Only the model download uses the network.
- A Mac that stays usable. If other apps need memory, MacInfer gives RAM back to macOS.
- Your own tools. Coding agents such as Claude Code, Codex, fx, OpenCode, Pi, and Zed can use the model through the local server.

## Models

MacInfer runs six model families today:

- Inkling-2-Mini from Thinking Machines, about 20 GB. It is small and quick, and it is the practical model for coding agents on a 24 GB Mac.
- Qwen4-35B-A3B from Qwen, 58.5 GB in its official FP8 release. It needs about 120 GB of free SSD space for the download and the repack. A Mac with an M5 Pro and 24 GB of RAM decodes it at up to 32 tokens per second (25.2 tokens per second on a 6 GB cache with `--cache-bonus 0.32`) and reads a 2,423-token prompt at 524 tokens per second.
- Gemma 4 26B-A4B from Google, 51.6 GB in its official BF16 release (50.5 GB text-only repack). It needs about 105 GB of free SSD space for the download and the repack. On an M5 Pro with 24 GB of RAM, it decodes at 9.2 to 13.4 tokens per second (9.2 tokens per second at 2.3K context with split-KV attention and dynamic memory return).
- DeepSeek-V4-Flash from DeepSeek, 284 billion parameters in 156 GB. It is larger than the RAM of most Macs, and it needs about 330 GB of free SSD space for the download and the repack.
- GLM-5.3-Flash from Zhipu AI, 328.4 GB in its official FP8 release (319.8 GB repacked). It needs about 665 GB of free SSD space for the download and the repack. It runs best on Macs with 128 GB or more of RAM.
- gpt-oss-20b from OpenAI, about 14 GB. It fits in RAM and answers single prompts fast.

More families are on the way. Each one has a [tracking issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). The [user guide](docs/usage.md) lists the sizes, the weight formats, and example speeds.

## MacInfer vs. Unsloth

Unsloth and MacInfer take opposite paths to run large mixture-of-experts models on a Mac.

Unsloth ships Dynamic GGUF quantizations and Unsloth Desktop. To fit a large model into limited RAM, Unsloth re-quantizes weights into lower bit widths (often 1 to 4 bits per weight). Unsloth Desktop then runs those files through `llama.cpp` or MLX. When a model still exceeds RAM, those engines fall back to `mmap` (operating system file paging) or partial table offloading.

MacInfer is a native C++ and Metal 4 inference engine built only for Apple silicon Macs. Instead of shrinking the weights, MacInfer keeps the official checkpoint bytes unchanged. It holds hot experts in RAM and streams cold experts directly from the SSD while the GPU computes.

| Area | MacInfer | Unsloth |
| --- | --- | --- |
| Model weights | Runs official checkpoint bytes with no re-quantization | Re-quantizes weights into custom low-bit GGUF files |
| Models larger than RAM | Built for SSD streaming: page-aligned records, direct SSD reads outside the macOS file cache, lookahead prefetch, and a fixed RAM cache | Compresses weights first, then falls back to `llama.cpp` or MLX offloading when RAM fills |
| Memory pressure on macOS | Monitors GPU memory stalls and returns cache blocks to macOS before swap builds up | Depends on the wrapped runtime and operating system paging |
| Target hardware | Native Metal 4 kernels built for Apple silicon (M2 and later) | Cross-platform wrapper over `llama.cpp` and MLX |

If you want exact official weights on a 16 GB or 24 GB Mac, choose MacInfer. You can run a 156 GB model such as `DeepSeek-V4-Flash-0731` with no re-quantization and no wait for third-party GGUF files.

## Use MacInfer from other apps

`macinfer serve` starts a local server that speaks the Anthropic Messages API and the OpenAI Chat Completions and Responses APIs. Apps on your Mac can then use the local model in place of a cloud model.

The server can ask apps for an API key. The key is a password that you choose. MacInfer does not create it, and no account or service gives it to you. To make a random key in a file that only your user can read, and to start the server with it:

```bash
openssl rand -hex 32 > ~/.macinfer-key
chmod 600 ~/.macinfer-key
macinfer serve ~/.macinfer/models/qwen4-35b-a3b-fp8 --api-key-file ~/.macinfer-key
```

Give the same key to your app. If you start the server without `--api-key-file`, it accepts any key. The server listens only on `127.0.0.1`, so other computers cannot connect to it.

While the server runs, send it a request from a second Terminal window. The model id is the name of the model folder, and the key goes in the `x-api-key` header:

```bash
curl http://127.0.0.1:8740/v1/messages \
  -H "content-type: application/json" \
  -H "x-api-key: $(head -n 1 ~/.macinfer-key)" \
  -d '{
    "model": "qwen4-35b-a3b-fp8",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Explain hash tables in three sentences."}]
  }'
```

Apps that speak the OpenAI API use the base URL `http://127.0.0.1:8740/v1` and send the key as a Bearer token:

```bash
curl http://127.0.0.1:8740/v1/chat/completions \
  -H "content-type: application/json" \
  -H "authorization: Bearer $(head -n 1 ~/.macinfer-key)" \
  -d '{
    "model": "qwen4-35b-a3b-fp8",
    "max_completion_tokens": 1024,
    "messages": [{"role": "user", "content": "Explain hash tables in three sentences."}]
  }'
```

Read [docs/coding-agents.md](docs/coding-agents.md) for the setup of each coding agent, and the [user guide](docs/usage.md#local-api-server) for the details of the API.

## Contribute

MacInfer is open source, and help is welcome. Here are good places to start:

- Port a new model family. Each [tracking issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) splits the port into stages that one person can finish.
- Run `macinfer bench` on your Mac and post the result in the [benchmark discussion](https://github.com/macinfer/macinfer/discussions/14).
- Try MacInfer with your coding agent, and report what works and what does not.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request. If you use AI tools, also read the [AI usage policy](AI_POLICY.md).

If MacInfer is useful to you, you can support its development on [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe).

## Learn more

- The [project page](https://macinfer.github.io/macinfer/) has an overview and a calculator that sizes a model for your Mac.
- The [user guide](docs/usage.md) explains all commands, the server, the memory use, and the build from source.
- The [design document](docs/design.md) and the [decision records](docs/adr/) explain how the engine works.
- [SECURITY.md](SECURITY.md) tells you how to report a security problem, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) lists the community rules.
- MacInfer uses the [Apache License 2.0](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the upstream code, the test data, and the build dependencies.
