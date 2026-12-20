<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 license"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 or later">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Sponsor"></a>
</p>

<p align="center">
  English · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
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
   macinfer chat qwen4-35b-a3b-fp8
   ```

Run `macinfer pull` or `macinfer chat` with no arguments to pick a model interactively on your Mac. The picker checks your RAM and free SSD space.

## Why MacInfer

You pay nothing per token, and your prompts never leave your computer.

- Large models on ordinary Macs. A MacBook Pro with 24 GB of RAM runs DeepSeek-V4-Flash, a 156 GB model, at 7.7 tokens per second.
- The official weights, unchanged. MacInfer runs the files that the model makers publish, without conversion to a smaller number format.
- Your data stays on your Mac. You need no account, the local server accepts connections only from your Mac, and MacInfer sends no telemetry. Only the model download uses the network.
- A Mac that stays usable. If other apps need memory, MacInfer gives RAM back to macOS.
- Your own tools. Coding agents such as Claude Code, Codex, fx, OpenCode, Pi, and Zed can use the model through the local server.

## Models

MacInfer runs seven open model families today. Each model needs about twice its size in free SSD space during setup. The first six run on a 24 GB Mac:

- Inkling-2-Mini from Thinking Machines (20 GB) is small and fast for coding agents.
- Qwen4-35B-A3B from Qwen (59 GB) is a coding model that streams well from the SSD.
- Mistral 5 Nano from Mistral AI (58 GB) is a 95B hybrid model that streams from the SSD.
- Gemma 4 26B-A4B from Google (51 GB) is a general model that streams from the SSD.
- DeepSeek-V4-Flash from DeepSeek (156 GB) is a 284B model that streams from the SSD.
- gpt-oss-20b from OpenAI (14 GB) fits in RAM and answers single prompts fast.
- Mistral 5 Flash from Mistral AI (248 GB) runs best on Macs with 64 GB or more of RAM.
- GLM-5.3-Flash from Zhipu AI (320 GB) runs best on Macs with 128 GB or more of RAM.

More families have [tracking issues](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Read the [user guide](docs/usage.md) for exact sizes, weight formats, and speeds.

## Use MacInfer with coding agents

`macinfer serve` starts a local server on `http://127.0.0.1:8740`. It speaks the Anthropic Messages API and the OpenAI Chat Completions and Responses APIs.

1. Start the server with a model name or folder:

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   You can also run `macinfer serve` with no arguments to pick a model and print copy-paste setup commands for your coding agent. Without `--api-key-file`, the server accepts any API key, such as `macinfer`. Only this Mac can connect to it.

2. Connect your coding agent. To start Claude Code in a second Terminal window, run:

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. For another coding agent, use its base URL and configuration file from the table below. Follow each link for the full configuration snippet:

| Coding agent | Status | Base URL | Configuration |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Tested | `http://127.0.0.1:8740` | Shell variables (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Tested | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Tested | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Tested | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Tested | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Tested | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Documented | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Documented | `http://127.0.0.1:8740` | Zed `settings.json` |

Read [docs/coding-agents.md](docs/coding-agents.md) for copy-paste configuration files, and read the [user guide](docs/usage.md#local-api-server) for API keys and direct `curl` examples.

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
