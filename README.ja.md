<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="最新リリース"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 ライセンス"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 以降">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="スポンサー"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · 日本語 · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer は、大規模なオープン言語モデルをあなたの Mac 上で動かします。クラウドサービスもアカウントも不要で、プロンプトはすべて自分のコンピュータ内に留まります。

MacInfer は mixture-of-experts モデル向けに作られています。この種のモデルは知識をエキスパートと呼ばれる多数の小さな部品に分割します。1 トークン（単語または単語の一部）を生成するときに使うのは、そのうちの数個だけです。MacInfer はよく使われるエキスパートを RAM に保持します。別のエキスパートが必要になると、SSD から読み込みます。そのため、搭載メモリよりはるかに大きなモデルを Mac で実行できます。

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B が mixture-of-experts モデルを解説し、続いてその NumPy コードを PyTorch に書き換えています。M5 Pro と 24 GB RAM を搭載した Mac 上でリアルタイムに動作します。最初の応答はエキスパートキャッシュが空の状態で 10 トークン/秒から始まり、2 回目の応答は 17 トークン/秒に達します。

## クイックスタート

M2 以降の Apple silicon を搭載した Mac と、macOS 27.2 以降が必要です。

1. Homebrew で MacInfer をインストールします。

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Qwen4-35B-A3B をダウンロードします。このコマンドはすべてのファイルを検証し、MacInfer 用にモデルを準備します。約 120 GB の SSD 空き容量が必要です。

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. チャットを開始します。

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

引数なしで `macinfer pull` や `macinfer chat` を実行すると、Mac 上で対話的にモデルを選択できます。選択画面では RAM と SSD の空き容量を確認します。

## MacInfer を選ぶ理由

トークンごとの課金は一切なく、プロンプトがコンピュータの外に出ることもありません。

- 普段使いの Mac で大規模モデルを動かす。24 GB RAM の MacBook Pro で、156 GB の DeepSeek-V4-Flash が 7.7 トークン/秒で動作します。
- 公式の重みをそのまま使う。MacInfer はモデル開発元が公開したファイルを、より小さい数値形式へ変換せずにそのまま実行します。
- データはあなたの Mac に残る。アカウントは不要で、ローカルサーバーは自分の Mac からの接続のみを受け付け、テレメトリは一切送信しません。ネットワークを使うのはモデルのダウンロード時だけです。
- Mac の快適さを保つ。他のアプリがメモリを必要とするとき、MacInfer は RAM を macOS に返却します。
- 使い慣れたツールと連携できる。Claude Code、Codex、fx、OpenCode、Pi、Zed などのコーディングエージェントがローカルサーバー経由でモデルを利用できます。

## モデル

MacInfer は現在 7 つのオープンモデルファミリーに対応しています。セットアップ時には、各モデルの約 2 倍の SSD 空き容量が必要です。最初の 6 つは 24 GB RAM の Mac で動作します。

- Thinking Machines の Inkling-2-Mini（20 GB）は小型かつ高速で、コーディングエージェント向けです。
- Qwen の Qwen4-35B-A3B（59 GB）は SSD からのストリーミングに適したコーディングモデルです。
- Mistral AI の Mistral 5 Nano（58 GB）は SSD からストリーミングできる 95B ハイブリッドモデルです。
- Google の Gemma 4 26B-A4B（51 GB）は SSD からのストリーミングに対応する汎用モデルです。
- DeepSeek の DeepSeek-V4-Flash（156 GB）は SSD からストリーミングできる 284B モデルです。
- OpenAI の gpt-oss-20b（14 GB）は RAM に収まり、単発プロンプトに高速応答します。
- Mistral AI の Mistral 5 Flash（248 GB）は 64 GB 以上の RAM を搭載した Mac で最もよく動作します。
- Zhipu AI の GLM-5.3-Flash（320 GB）は 128 GB 以上の RAM を搭載した Mac で最もよく動作します。

追加予定のモデルファミリーは[トラッキング issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) にあります。正確なサイズ、重み形式、速度については[ユーザーガイド](docs/usage.md)を参照してください。

## コーディングエージェントで MacInfer を使う

`macinfer serve` は `http://127.0.0.1:8740` でローカルサーバーを起動します。Anthropic Messages API、OpenAI Chat Completions API、Responses API に対応しています。

1. モデル名またはフォルダを指定してサーバーを起動します。

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   引数なしで `macinfer serve` を実行すると、モデルを対話的に選び、コーディングエージェント向けのコピー用設定スニペットを表示できます。`--api-key-file` を指定しない場合、サーバーは `macinfer` など任意の API キーを受け付けます。このサーバーに接続できるのはこの Mac だけです。

2. コーディングエージェントを接続します。別のターミナルウィンドウで Claude Code を起動するには、次を実行します。

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. 別のコーディングエージェントを使う場合は、下の表からベース URL と設定ファイルを確認してください。各リンク先に完全な設定スニペットがあります。

| コーディングエージェント | 状態 | ベース URL | 設定 |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | 検証済み | `http://127.0.0.1:8740` | シェル変数（`ANTHROPIC_*`） |
| [Codex](docs/coding-agents.md#codex-tested) | 検証済み | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | 検証済み | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | 検証済み | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | 検証済み | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | 検証済み | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | ドキュメント記載 | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | ドキュメント記載 | `http://127.0.0.1:8740` | Zed `settings.json` |

コピーしてそのまま使える設定ファイルは [docs/coding-agents.md](docs/coding-agents.md) を、API キーと `curl` の直接利用例は[ユーザーガイド](docs/usage.md#local-api-server)を参照してください。

## 貢献する

MacInfer はオープンソースプロジェクトであり、貢献を歓迎します。始めやすい項目は次の通りです。

- 新しいモデルファミリーの移植。各[トラッキング issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) は、1 人で完了できる段階に分割されています。
- お使いの Mac で `macinfer bench` を実行し、結果を[ベンチマークディスカッション](https://github.com/macinfer/macinfer/discussions/14)に投稿する。
- お使いのコーディングエージェントで MacInfer を試し、動作した点と問題点を報告する。

プルリクエストを出す前に [CONTRIBUTING.md](CONTRIBUTING.md) を読んでください。AI ツールを使う場合は [AI 利用ポリシー](AI_POLICY.md) も読んでください。

MacInfer が役に立ったら、[GitHub Sponsors](https://github.com/sponsors/JonathanBerhe) で開発を支援できます。

## さらに詳しく

- [プロジェクトページ](https://macinfer.github.io/macinfer/?lang=ja)には概要と、お使いの Mac 向けにモデルサイズを見積もる計算ツールがあります。
- [ユーザーガイド](docs/usage.md)では、すべてのコマンド、サーバー、メモリ使用量、ソースからのビルド方法を説明しています。
- [設計ドキュメント](docs/design.md)と[意思決定記録（ADR）](docs/adr/)では、エンジンの仕組みを解説しています。
- セキュリティ問題の報告方法は [SECURITY.md](SECURITY.md)、コミュニティルールは [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) に記載しています。
- MacInfer は [Apache License 2.0](LICENSE) を採用しています。[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にアップストリームコード、テストデータ、ビルド依存関係を記載しています。
