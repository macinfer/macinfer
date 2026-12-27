"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["ja"] = {
  metaDescription:
    "最先端の mixture-of-experts モデルをあなたの Mac 上で動かします。よく使うエキスパートを RAM に保ち、残りを NVMe SSD からストリーミングして、Anthropic および OpenAI API をローカル提供します。",
  strings: {
    "nav.homeLabel": "MacInfer ホーム",
    "nav.primaryLabel": "メインナビゲーション",
    "nav.mobileLabel": "モバイルナビゲーション",
    "nav.langLabel": "言語",
    "nav.quickstart": "クイックスタート",
    "nav.apis": "API",
    "nav.calculator": "計算ツール",
    "nav.benchmarks": "ベンチマーク",
    "nav.models": "モデル",
    "nav.docs": "ドキュメント",
    "nav.github": "GitHub",
    "nav.menu": "メニュー",
    "nav.close": "閉じる",
    "ui.copy": "コピー",
    "ui.copied": "コピー済み",
    "hero.title": "最先端 MoE モデルをあなたの Mac で動かす",
    "hero.lead":
      "よく使われるエキスパートをユニファイド RAM に保持し、残りを NVMe SSD からストリーミングして公式チェックポイントをそのまま実行します。クラウド API も再量子化も不要で、他のアプリがメモリを必要とすると RAM を自動で返却します。",
    "hero.ctaStart": "はじめる",
    "hero.ctaSize": "Mac を試算する",
    "hero.proof1Val": "24 GB RAM で 284B",
    "hero.proof1Desc": "DeepSeek-V4-Flash（156 GB）が厳密ルーティングで 7.7 tok/s、キャッシュ考慮で 10.0 tok/s",
    "hero.proof2Val": "再量子化ゼロ",
    "hero.proof2Desc": "公式の 4-bit / 8-bit チェックポイントをバイト単位で検証",
    "hero.proof3Val": "Anthropic・OpenAI API 対応",
    "hero.tabChat": "ターミナルチャット",
    "hero.tabServe": "ローカル API サーバー",
    "hero.tabRepack": "モデルの準備",
    "qs.title": "クイックスタート",
    "server.title": "コーディングエージェントとアプリ向けのローカル API",
    "server.colApi": "API",
    "server.colRoute": "ルート",
    "server.colUsedBy": "利用ツール",
    "server.usedOpenai": "fx、OpenAI SDK ベースのアプリ",
    "server.codeTitle": "Qwen4-35B-A3B を配信して 1 リクエスト送る",
    "why.title": "MacInfer を選ぶ理由",
    "why.lead": "MacInfer は大規模なオープンモデルをあなたの Mac 上で実行します。トークン課金はなく、プロンプトが外部に出ることはありません。",
    "why.colCap": "機能",
    "why.colEngine": "MacInfer",
    "why.r1Title": "RAM を超える MoE モデル",
    "why.r1Desc": "先読みプリフェッチ付きでコールドエキスパートを NVMe SSD からストリーミングします。DeepSeek-V4-Flash（156 GB）が 24 GB 環境で 7.7 tok/s で動作します。",
    "why.r2Title": "公式チェックポイントの重み",
    "why.r2Desc": "MXFP4、NVFP4、MXFP8、FP8、BF16 をそのまま実行します。リパック処理で値を変更することはありません。",
    "why.r3Title": "データは Mac の中に留まる",
    "why.r3Desc": "アカウントもテレメトリも不要です。ローカルサーバーはこの Mac からの接続だけを受け付け、通信するのはモデルのダウンロード時だけです。",
    "why.r4Title": "メモリ負荷時も快適な Mac",
    "why.r4Desc": "メモリ監視機能が 512 MiB ～ 1.4 GB のキャッシュブロックを macOS に返却します",
    "why.r5Title": "エージェントワークフロー連携",
    "why.r5Desc": "RAM + SSD のプロンプト再利用を備えたローカル Anthropic・OpenAI API",
    "calc.title": "Mac サイジング計算ツール",
    "calc.lead": "チップ、ユニファイド RAM 容量、モデルを選んで自動エキスパートキャッシュと推奨コマンドを見積もります",
    "calc.chip": "チップ",
    "calc.ram": "ユニファイド RAM",
    "calc.model": "モデル",
    "calc.legendFixed": "固定重み + 状態:",
    "calc.legendCache": "エキスパートキャッシュ:",
    "calc.legendOs": "macOS + 余裕分:",
    "calc.kvExperts": "RAM 内のエキスパート",
    "calc.kvBw": "RAM 帯域幅",
    "calc.kvDisk": "SSD 上のリパック容量",
    "calc.kvCommands": "コマンド",
    "calc.verdictLow": "{ram} GB では固定重み（{fixed} GB）のためエキスパート用の RAM が少なくなります",
    "calc.verdictFull": "{ram} GB のユニファイド RAM にすべてのエキスパートが収まります。ウォームアップ後の SSD 読み込みはゼロです。",
    "calc.verdictGptOss16": "16 GB の Mac では --cache-gb 4 を指定して macOS や他のアプリ用の RAM を確保しつつ、コールドエキスパートを SSD からストリーミングしてください",
    "calc.verdictStream": "約 {pct}% のエキスパートが RAM に常駐し、残りのコールドエキスパートを SSD からストリーミングします",
    "bench.title": "ベンチマーク",
    "bench.tabModels": "モデル",
    "bench.tabStreaming": "ストリーミングとメモリ監視",
    "models.title": "対応モデル",
    "models.lead": "公式チェックポイントでテキスト生成を実行できる 7 つのオープンウェイト MoE ファミリー",
    "models.colModel": "モデル",
    "models.colParams": "パラメータ数",
    "models.colFormats": "形式",
    "models.colRepack": "リパック容量",
    "models.colDecode": "デコード（M5 Pro 24 GB）",
    "models.colPrefill": "プリフィル",
    "models.gptDecode": "65 ～ 67 tok/s",
    "models.gptDecodeSub": "RAM 常駐",
    "models.gptPrefill": "2,179 ～ 2,804 tok/s",
    "models.gptPrefillSub": "1K ～ 8K プロンプト",
    "models.inkDecode": "24.8 ～ 25.0 tok/s",
    "models.inkDecodeSub": "6 GB キャッシュ",
    "models.inkPrefillSub": "2.1 秒 / 1K トークン",
    "models.qwenDecode": "30.5 ～ 32.0 tok/s",
    "models.qwenDecodeSub": "10 GB キャッシュ · 6 GB ボーナス付き 25.2",
    "models.qwenPrefillSub": "4.6 秒 / 2.4K トークン",
    "models.dsDecodeSub": "キャッシュボーナス付き 10.0",
    "models.dsPrefillSub": "10.4 秒 / 2K トークン",
    "models.gemmaDecode": "9.2 ～ 13.4 tok/s",
    "models.gemmaDecodeSub": "2.3K コンテキスト / コーディング",
    "models.gemmaPrefill": "28 ～ 31 tok/s",
    "models.gemmaPrefillSub": "3.3 ～ 5.9 秒 / ターン",
    "models.m5DecodeSub": "8.3 GB キャッシュ · ボーナス適用時 20.5",
    "models.m5PrefillSub": "7.3 秒 / 1K トークン",
    "footer.license": "MacInfer · Apache License 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "設計",
    "footer.contributing": "貢献",
    "footer.security": "セキュリティ",
    "footer.notices": "権利表記"
  },
  html: {
    "hero.proof3DescHtml": "コーディングエージェントや SDK 向けのローカル <code>127.0.0.1:8740</code> バックエンド",
    "qs.footnoteHtml":
      '引数なしで <code>macinfer pull</code>、<code>macinfer chat</code>、<code>macinfer serve</code> を実行して対話的にモデルを選ぶこともできます。ソースからビルドしたい場合は、<a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.ja.md" data-repo-path="blob/main/README.ja.md" data-readme-link="true" target="_blank" rel="noopener">README</a> の CMake 手順に従ってください。',
    "server.leadHtml":
      "<code>macinfer serve</code> は、この Mac だけから接続できるサーバーを <code>127.0.0.1:8740</code> で起動します。次の 3 つの API に対応しています。",
    "bench.leadHtml":
      "Apple M5 Pro・24 GB RAM（公称 307 GB/s、実測 287.8 GB/s）、macOS 27.2.1、Xcode 27.3 の Release ビルドで計測。濃いバーが現在の MacInfer、灰色のバーが以前のビルドです。再現スクリプトは <code>bench/</code> にあります。"
  },
  quickstart: {
    step1: {
      title: "1. MacInfer をインストール",
      desc: "Homebrew で macinfer と macinfer-repack をインストールします"
    },
    models: {
      inkling: [
        {
          title: "2. Inkling-2-Mini（20 GB）をダウンロード",
          desc: "pull が Hugging Face から公式チェックポイントを取得し、全チェックサムを検証してルーティング対象エキスパートを ~/.macinfer/models にリパックします"
        },
        {
          title: "3. チャットを開始",
          desc: "ターミナル上でターンをまたいで会話状態を維持します"
        }
      ],
      mistral5: [
        {
          title: "2. Mistral 5 Nano（63.3 GB）をダウンロード",
          desc: "pull が Hugging Face から公式の MXFP4・BF16 チェックポイントを取得し、ビジョンと MTP の重みを除いた 57.9 GB のテキスト重みをリパックします。"
        },
        {
          title: "3. チャットを開始",
          desc: "Tekken v15 トークナイザー、自動キャッシュサイズ調整、動的メモリ監視を使います。推論なしの回答には --effort off を指定します。"
        }
      ],
      gemma4: [
        {
          title: "2. Gemma 4 26B-A4B（51.6 GB）をダウンロード",
          desc: "pull が Hugging Face から公式 BF16 チェックポイントを取得し、全ファイルを検証してビジョンタワーを除いた 50.5 GB のテキスト重みをリパックします。"
        },
        {
          title: "3. チャットを開始",
          desc: "split-KV アテンション、自動キャッシュサイズ調整、動的メモリ監視を使います。思考モードには --effort high を指定します。"
        }
      ],
      gptoss: [
        {
          title: "2. gpt-oss-20b（14 GB）をダウンロード",
          desc: "pull は MacInfer が読み込む MXFP4 と BF16 ファイルのみ（41.3 GB 中 13.8 GB）を取得し、チェックサム検証後にリパックします"
        },
        {
          title: "3. テキストを生成",
          desc: "デフォルトで GPU 実行します。16 GB Mac では --cache-gb 4 を、CPU 演算には --cpu を指定します。"
        }
      ],
      qwen: [
        {
          title: "2. Qwen4-35B-A3B-FP8（60 GB）をダウンロード",
          desc: "pull が Hugging Face から公式 FP8 リリースを取得し、全チェックサムを検証してリパックします。SSD 容量は 58.5 GB 必要です。MacInfer は量子化を行わないため BF16 版は拒否します。"
        },
        {
          title: "3. チャットを開始",
          desc: "自動キャッシュとメモリ監視を使用します。小さいキャッシュで SSD 読み込みを減らすには --cache-bonus 0.32、推論なしの応答には --effort off を指定します。"
        }
      ],
      deepseek: [
        {
          title: "2. DeepSeek-V4-Flash-0731（167 GB）をダウンロード",
          desc: "pull はまずダウンロードと 156 GB のリパックに必要な SSD 空き容量を確認します。途中で止まっても同じコマンドで再開できます。"
        },
        {
          title: "3. チャットを開始",
          desc: "自動キャッシュ調整、メモリ監視、--cache-bonus 0.32 を使用します（厳密ルーティングは 0 を指定）"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "デコード速度",
          sub: "モデルが回答を出力するときの 1 秒あたりのトークン数",
          bars: [
            "gpt-oss-20b（全エキスパート RAM 常駐）",
            "Inkling-2-Mini（固定 6 GB キャッシュ）",
            "Inkling-2-Mini（8 GB キャッシュ、31.2K コンテキスト）",
            "Qwen4-35B-A3B（10 GB キャッシュ）",
            "Qwen4-35B-A3B（6 GB キャッシュ、キャッシュボーナス 0.32、2.4K プロンプト）",
            "Qwen4-35B-A3B（6 GB キャッシュ、厳密ルーター、2.4K プロンプト）",
            "Mistral 5 Nano（8.3 GB キャッシュ、厳密ルーター）",
            "Gemma 4 26B-A4B（自動キャッシュ、ウォーム済みコーディングターン）",
            "DeepSeek-V4-Flash（8 GB キャッシュ、キャッシュボーナス 0.32）",
            "Gemma 4 26B-A4B（自動キャッシュ、2.3K コンテキスト、split-KV）",
            "DeepSeek-V4-Flash（8 GB キャッシュ、厳密ルーター）"
          ]
        },
        {
          title: "プロンプト速度（プリフィル）",
          sub: "モデルがプロンプト全体を読み込むときの 1 秒あたりのトークン数",
          bars: [
            "gpt-oss-20b（全エキスパート RAM 常駐、1,024 トークン）",
            "gpt-oss-20b（全エキスパート RAM 常駐、2,048 トークン）",
            "gpt-oss-20b（全エキスパート RAM 常駐、8,192 トークン）",
            "Inkling-2-Mini（8 GB キャッシュ、1,024 トークン）",
            "Qwen4-35B-A3B（6 GB キャッシュ、2,423 トークン）",
            "DeepSeek-V4-Flash（8 GB キャッシュ、2,048 トークン）",
            "Mistral 5 Nano（8.3 GB キャッシュ、1,016 トークン）"
          ]
        }
      ],
      footnote: "gpt-oss-20b は RAM に収まります。他のモデルは SSD からキャッシュへエキスパートをストリーミングします。"
    },
    streaming: {
      groups: [
        {
          title: "DeepSeek-V4-Flash ビルド別デコード速度",
          sub: "24 GB RAM 上で公式 156 GB リパックを SSD ストリーミングした際のトークン/秒",
          bars: [
            "キャッシュ考慮ルーティング（キャッシュボーナス 0.32、コーディング）",
            "厳密ルーター（プリフェッチ、単一プール、先行エンコード）",
            "並列カーネル（プリフェッチ導入前）",
            "初回 GPU ストリーミングビルド（8 GB キャッシュ）"
          ]
        },
        {
          title: "普段のアプリを開いた状態での Inkling-2-Mini デコード速度",
          sub: "他のアプリが RAM に負荷をかけている間の 3 ラウンド中央値（トークン/秒）",
          bars: [
            "Inkling-2-Mini（メモリ監視オン）",
            "Inkling-2-Mini（メモリ監視オフ）"
          ]
        },
        {
          title: "DeepSeek-V4-Flash ルーティング品質",
          sub: "品質評価スイート 100 問中の正解数",
          bars: [
            "DeepSeek-V4-Flash（キャッシュボーナス 0.32）",
            "DeepSeek-V4-Flash（厳密ルーター、BF16 KV キャッシュ）"
          ]
        }
      ],
      footnote: "オプションの 84 MB DeepSeek-V4 予測器を使うと SSD 読み込みを 17 ～ 20% 削減し、デコードを 6.8 ～ 6.9% 高速化します。"
    }
  }
};
