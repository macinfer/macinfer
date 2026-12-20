<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="最新发布版本"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 许可证"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 或更新芯片">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="赞助"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · 简体中文 · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer 在你的 Mac 上本地运行大型开源语言模型。不需要云服务，也不需要账号，你的提示词始终留在自己的电脑上。

MacInfer 专为混合专家（mixture-of-experts）模型设计。这类模型将知识拆分为许多称为专家（expert）的小模块。每生成一个 token（一个词或词的一部分），模型只使用其中少数几个专家。MacInfer 将模型最常用的专家保留在内存中。当模型需要其他专家时，MacInfer 会从 SSD 读取。这样你的 Mac 就能运行远大于其内存容量的模型。

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B 解释混合专家模型，随后将其 NumPy 代码改写为 PyTorch。它在配备 M5 Pro 芯片和 24 GB 内存的 Mac 上实时运行。第一次回答在专家缓存为空时以每秒 10 个 token 启动，第二次回答达到每秒 17 个 token。

## 快速开始

你需要一台搭载 Apple silicon（M2 或更新芯片）且运行 macOS 27.2 或更新版本的 Mac。

1. 使用 Homebrew 安装 MacInfer：

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. 下载 Qwen4-35B-A3B。该命令会校验每个文件，并为 MacInfer 准备模型。你需要约 120 GB 的可用 SSD 空间：

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. 开始对话：

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

不带参数运行 `macinfer pull` 或 `macinfer chat` 可以在你的 Mac 上交互式选择模型。选择器会检查你的内存和可用 SSD 空间。

## 为什么选择 MacInfer

你无需按 token 付费，且你的提示词永远不会离开你的电脑。

- 在普通 Mac 上运行大模型。配备 24 GB 内存的 MacBook Pro 可以以每秒 7.7 个 token 运行 156 GB 的 DeepSeek-V4-Flash 模型。
- 保持官方权重不变。MacInfer 直接运行模型发布方提供的权重文件，不将其转换为更低精度的数值格式。
- 数据留在你的 Mac 上。无需账号，本地服务器只接受来自本机的连接，且 MacInfer 不发送任何遥测数据。只有下载模型时会使用网络。
- Mac 保持流畅可用。当其他应用需要内存时，MacInfer 会将内存归还给 macOS。
- 适配你常用的工具。Claude Code、Codex、fx、OpenCode、Pi 和 Zed 等编程助手都可以通过本地服务器使用模型。

## 模型

MacInfer 目前支持七个开源模型家族。每个模型在准备阶段大约需要其自身体积两倍的可用 SSD 空间。前六个模型均可在 24 GB 内存的 Mac 上运行：

- Thinking Machines 的 Inkling-2-Mini（20 GB）：体积小且速度快，适合编程助手。
- Qwen 的 Qwen4-35B-A3B（59 GB）：擅长编程，适合从 SSD 流式加载。
- Mistral AI 的 Mistral 5 Nano（58 GB）：95B 参数混合架构模型，支持从 SSD 流式加载。
- Google 的 Gemma 4 26B-A4B（51 GB）：通用模型，适合从 SSD 流式加载。
- DeepSeek 的 DeepSeek-V4-Flash（156 GB）：284B 参数模型，支持从 SSD 流式加载。
- OpenAI 的 gpt-oss-20b（14 GB）：可完全放入内存，单轮提示响应很快。
- Mistral AI 的 Mistral 5 Flash（248 GB）：在 64 GB 或更大内存的 Mac 上运行效果最佳。
- Zhipu AI 的 GLM-5.3-Flash（320 GB）：在 128 GB 或更大内存的 Mac 上运行效果最佳。

更多模型家族可在[跟踪 issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) 中查看。关于精确体积、权重格式和速度，请阅读[用户指南](docs/usage.md)。

## 搭配编程助手使用 MacInfer

`macinfer serve` 会在 `http://127.0.0.1:8740` 启动本地服务器。它支持 Anthropic Messages API，以及 OpenAI Chat Completions 和 Responses API。

1. 指定模型名称或目录启动服务器：

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   你也可以不带参数运行 `macinfer serve` 来交互式选择模型，并直接输出适配编程助手的配置片段。未指定 `--api-key-file` 时，服务器会接受任意 API 密钥，例如 `macinfer`。只有这台 Mac 可以连接到该服务器。

2. 连接你的编程助手。要在第二个终端窗口中启动 Claude Code，请运行：

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. 如使用其他编程助手，请参考下表中的基础 URL 和配置文件。点击链接可查看完整配置片段：

| 编程助手 | 状态 | 基础 URL | 配置方式 |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | 已测试 | `http://127.0.0.1:8740` | Shell 变量（`ANTHROPIC_*`） |
| [Codex](docs/coding-agents.md#codex-tested) | 已测试 | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | 已测试 | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | 已测试 | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | 已测试 | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | 已测试 | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | 有文档 | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | 有文档 | `http://127.0.0.1:8740` | Zed `settings.json` |

阅读 [docs/coding-agents.md](docs/coding-agents.md) 获取可直接复制的配置文件，阅读[用户指南](docs/usage.md#local-api-server)了解 API 密钥和直接 `curl` 示例。

## 参与贡献

MacInfer 是开源项目，欢迎参与贡献。你可以从以下方向开始：

- 移植新的模型家族。每个[跟踪 issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) 都将移植拆分为一个人即可完成的阶段。
- 在你的 Mac 上运行 `macinfer bench`，并将结果发布到[基准测试讨论区](https://github.com/macinfer/macinfer/discussions/14)。
- 使用你常用的编程助手试用 MacInfer，并反馈哪些功能正常、哪些存在问题。

提交 Pull Request 前请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。如果你使用了 AI 工具，也请阅读 [AI 使用政策](AI_POLICY.md)。

如果 MacInfer 对你有帮助，可以在 [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe) 上赞助其开发。

## 了解更多

- [项目主页](https://macinfer.github.io/macinfer/?lang=zh-CN)提供项目概览，以及为你的 Mac 评估模型配置的计算器。
- [用户指南](docs/usage.md)说明了所有命令、服务器、内存占用和源码构建方法。
- [设计文档](docs/design.md)和[决策记录](docs/adr/)解释了引擎的工作原理。
- [SECURITY.md](SECURITY.md) 说明如何报告安全问题，[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) 列出了社区行为准则。
- MacInfer 采用 [Apache License 2.0](LICENSE) 许可。[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 列出了上游代码、测试数据和构建依赖。
