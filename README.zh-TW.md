<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="最新发布版本"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 授權條款"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 或更新晶片">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="贊助"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · 繁體中文 · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer 在你的 Mac 上本機執行大型開源語言模型。不需要雲端服務，也不需要帳號，你的提示詞始終留在自己的電腦上。

MacInfer 專為混合專家（mixture-of-experts）模型設計。這類模型將知識拆分成許多稱為專家（expert）的小模組。每產生一個 token（一個詞或詞的一部分），模型只會使用其中少數幾個專家。MacInfer 會將模型最常使用的專家留在記憶體中。當模型需要其他專家時，MacInfer 會從 SSD 讀取。因此你的 Mac 可以執行遠大於其記憶體容量的模型。

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B 解釋混合專家模型，接著將它的 NumPy 程式碼改寫成 PyTorch。它在配備 M5 Pro 晶片與 24 GB 記憶體的 Mac 上即時執行。第一次回答在專家快取為空時以每秒 10 個 token 開始，第二次回答達到每秒 17 個 token。

## 快速開始

你需要一台搭載 Apple silicon（M2 或更新晶片）且執行 macOS 27.2 或更新版本的 Mac。

1. 使用 Homebrew 安裝 MacInfer：

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. 下載 Qwen4-35B-A3B。這個指令會驗證每個檔案，並為 MacInfer 準備好模型。你需要約 120 GB 的可用 SSD 空間：

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. 開始對話：

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

不帶參數執行 `macinfer pull` 或 `macinfer chat` 可在你的 Mac 上以互動選單挑選模型。選單會檢查你的記憶體與可用 SSD 空間。

## 為什麼選擇 MacInfer

你不需要按 token 付費，而且你的提示詞永遠不會離開你的電腦。

- 在一般 Mac 上執行大型模型。配備 24 GB 記憶體的 MacBook Pro 可以以每秒 7.7 個 token 執行 156 GB 的 DeepSeek-V4-Flash 模型。
- 保留官方權重原貌。MacInfer 直接執行模型發布者提供的檔案，不會轉換為較低精度的數值格式。
- 資料留在你的 Mac 上。不需要帳號，本機伺服器僅接受來自這台 Mac 的連線，且 MacInfer 不會傳送任何遙測資料。只有下載模型時會使用網路。
- Mac 保持順暢可用。當其他應用程式需要記憶體時，MacInfer 會將記憶體歸還給 macOS。
- 搭配你習慣的工具。Claude Code、Codex、fx、OpenCode、Pi 與 Zed 等程式開發助手都能透過本機伺服器使用模型。

## 模型

MacInfer 目前支援七個開源模型家族。每個模型在準備階段大約需要自身大小兩倍的可用 SSD 空間。前六個模型都可在 24 GB 記憶體的 Mac 上執行：

- Thinking Machines 的 Inkling-2-Mini（20 GB）：體積小且速度快，適合程式開發助手。
- Qwen 的 Qwen4-35B-A3B（59 GB）：擅長寫程式，適合從 SSD 串流載入。
- Mistral AI 的 Mistral 5 Nano（58 GB）：95B 參數混合架構模型，支援從 SSD 串流載入。
- Google 的 Gemma 4 26B-A4B（51 GB）：通用型模型，適合從 SSD 串流載入。
- DeepSeek 的 DeepSeek-V4-Flash（156 GB）：284B 參數模型，支援從 SSD 串流載入。
- OpenAI 的 gpt-oss-20b（14 GB）：可完整放進記憶體，單輪提示回應很快。
- Mistral AI 的 Mistral 5 Flash（248 GB）：在配備 64 GB 或以上記憶體的 Mac 上執行效果最佳。
- Zhipu AI 的 GLM-5.3-Flash（320 GB）：在配備 128 GB 或以上記憶體的 Mac 上執行效果最佳。

更多模型家族請參考[追蹤 issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel)。如需確切大小、權重格式與速度，請閱讀[使用者指南](docs/usage.md)。

## 搭配程式開發助手使用 MacInfer

`macinfer serve` 會在 `http://127.0.0.1:8740` 啟動本機伺服器。它支援 Anthropic Messages API，以及 OpenAI Chat Completions 與 Responses API。

1. 指定模型名稱或資料夾啟動伺服器：

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   你也可以不帶參數執行 `macinfer serve` 互動挑選模型，並直接印出可直接複製的程式開發助手設定片段。若未加上 `--api-key-file`，伺服器會接受任何 API 金鑰，例如 `macinfer`。只有這台 Mac 能連上它。

2. 連接你的程式開發助手。若要在第二個終端機視窗中啟動 Claude Code，請執行：

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. 若使用其他程式開發助手，請依照下表的基礎 URL 與設定檔進行設定。點擊連結可查看完整設定範例：

| 程式開發助手 | 狀態 | 基礎 URL | 設定方式 |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | 已測試 | `http://127.0.0.1:8740` | Shell 變數（`ANTHROPIC_*`） |
| [Codex](docs/coding-agents.md#codex-tested) | 已測試 | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | 已測試 | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | 已測試 | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | 已測試 | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | 已測試 | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | 有文件 | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | 有文件 | `http://127.0.0.1:8740` | Zed `settings.json` |

閱讀 [docs/coding-agents.md](docs/coding-agents.md) 取得可直接複製的設定檔，並閱讀[使用者指南](docs/usage.md#local-api-server)了解 API 金鑰與直接 `curl` 範例。

## 參與貢獻

MacInfer 是開源專案，歡迎各種協助。以下是很好的起點：

- 移植新的模型家族。每個[追蹤 issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) 都將移植拆成單人即可完成的階段。
- 在你的 Mac 上執行 `macinfer bench`，並將結果張貼到[基準測試討論串](https://github.com/macinfer/macinfer/discussions/14)。
- 用你慣用的程式開發助手試用 MacInfer，並回報哪些功能可行、哪些有問題。

開啟 Pull Request 前請先閱讀 [CONTRIBUTING.md](CONTRIBUTING.md)。如果你使用了 AI 工具，也請閱讀 [AI 使用政策](AI_POLICY.md)。

如果 MacInfer 對你有幫助，可以在 [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe) 上贊助開發。

## 了解更多

- [專案網站](https://macinfer.github.io/macinfer/?lang=zh-TW)提供專案概覽，以及幫你估算 Mac 可跑模型的計算機。
- [使用者指南](docs/usage.md)說明所有指令、伺服器、記憶體使用方式與從原始碼建置的步驟。
- [設計文件](docs/design.md)與[決策記錄](docs/adr/)解釋引擎的運作原理。
- [SECURITY.md](SECURITY.md) 說明如何回報安全性問題，[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) 列出社群規範。
- MacInfer 採用 [Apache License 2.0](LICENSE)。[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 列出上游程式碼、測試資料與建置相依項目。
