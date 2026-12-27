"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["zh-TW"] = {
  metaDescription:
    "在你的 Mac 上執行前沿混合專家模型。常用專家常駐記憶體，其餘從 NVMe SSD 串流讀取，並在本機提供 Anthropic 與 OpenAI API。",
  strings: {
    "nav.homeLabel": "MacInfer 首頁",
    "nav.primaryLabel": "主導覽",
    "nav.mobileLabel": "行動裝置導覽",
    "nav.langLabel": "語言",
    "nav.quickstart": "快速開始",
    "nav.apis": "API",
    "nav.calculator": "容量計算機",
    "nav.benchmarks": "基準測試",
    "nav.models": "模型",
    "nav.docs": "文件",
    "nav.github": "GitHub",
    "nav.menu": "選單",
    "nav.close": "關閉",
    "ui.copy": "複製",
    "ui.copied": "已複製",
    "hero.title": "在你的 Mac 上執行前沿 MoE 模型",
    "hero.lead":
      "將常用專家留在統一記憶體中，其餘從 NVMe SSD 串流載入，直接執行未經改動的官方權重。不需要雲端 API，不重新量化，且專家快取會在其他應用程式需要記憶體時主動歸還 RAM。",
    "hero.ctaStart": "快速開始",
    "hero.ctaSize": "評估你的 Mac",
    "hero.proof1Val": "24 GB 記憶體跑 284B",
    "hero.proof1Desc": "DeepSeek-V4-Flash（156 GB）精確路由 7.7 tok/s，快取感知路由 10.0 tok/s",
    "hero.proof2Val": "零重新量化",
    "hero.proof2Desc": "官方 4-bit 與 8-bit 權重逐位元組驗證一致",
    "hero.proof3Val": "Anthropic 與 OpenAI API",
    "hero.tabChat": "終端機對話",
    "hero.tabServe": "本機 API 伺服器",
    "hero.tabRepack": "準備模型",
    "qs.title": "快速開始",
    "server.title": "供程式開發助手與應用程式使用的本機 API",
    "server.colApi": "API",
    "server.colRoute": "路由",
    "server.colUsedBy": "適用工具",
    "server.usedOpenai": "fx 及以 OpenAI SDK 建置的應用程式",
    "server.codeTitle": "啟動 Qwen4-35B-A3B 服務並送出一次請求",
    "why.title": "為什麼選擇 MacInfer",
    "why.lead": "MacInfer 在你的 Mac 上本機執行大型開源模型。不需按 token 付費，提示詞永遠不會離開你的電腦。",
    "why.colCap": "能力",
    "why.colEngine": "MacInfer",
    "why.r1Title": "超越記憶體容量的 MoE 模型",
    "why.r1Desc": "透過前瞻預取從 NVMe SSD 串流載入冷專家。DeepSeek-V4-Flash（156 GB）在 24 GB 記憶體上解碼達 7.7 tok/s。",
    "why.r2Title": "官方原始權重",
    "why.r2Desc": "原樣執行 MXFP4、NVFP4、MXFP8、FP8 與 BF16。重新打包不會更動任何一個數值。",
    "why.r3Title": "資料留在你的 Mac 上",
    "why.r3Desc": "無需帳號，沒有遙測。本機伺服器僅接受本機連線，只有下載模型時會使用網路。",
    "why.r4Title": "記憶體吃緊時依然順暢",
    "why.r4Desc": "記憶體監視器會將 512 MiB 至 1.4 GB 的快取區塊歸還給 macOS",
    "why.r5Title": "整合開發代理工作流",
    "why.r5Desc": "本機 Anthropic 與 OpenAI API，支援 RAM + SSD 提示詞重用",
    "calc.title": "Mac 容量計算機",
    "calc.lead": "選擇晶片、統一記憶體大小與模型，估算自動專家快取與建議指令",
    "calc.chip": "晶片",
    "calc.ram": "統一記憶體",
    "calc.model": "模型",
    "calc.legendFixed": "固定權重 + 狀態：",
    "calc.legendCache": "專家快取：",
    "calc.legendOs": "macOS + 餘量：",
    "calc.kvExperts": "常駐記憶體專家比例",
    "calc.kvBw": "記憶體頻寬",
    "calc.kvDisk": "SSD 重新打包大小",
    "calc.kvCommands": "支援指令",
    "calc.verdictLow": "在 {ram} GB 記憶體上，固定權重（{fixed} GB）留給專家的空間不多",
    "calc.verdictFull": "在 {ram} GB 統一記憶體上所有專家皆可完全常駐。預熱後零 SSD 讀取。",
    "calc.verdictGptOss16": "在 16 GB Mac 上加上 --cache-gb 4，為 macOS 與其他應用程式留出記憶體，同時從 SSD 串流載入冷專家",
    "calc.verdictStream": "約 {pct}% 的專家常駐記憶體，其餘冷專家從 SSD 串流載入",
    "bench.title": "基準測試",
    "bench.tabModels": "模型",
    "bench.tabStreaming": "串流載入與記憶體監視",
    "models.title": "支援的模型",
    "models.lead": "七個開源權重 MoE 模型家族，直接執行官方權重進行文字生成",
    "models.colModel": "模型",
    "models.colParams": "參數量",
    "models.colFormats": "格式",
    "models.colRepack": "打包大小",
    "models.colDecode": "解碼速度（M5 Pro 24 GB）",
    "models.colPrefill": "預填充速度",
    "models.gptDecode": "65 至 67 tok/s",
    "models.gptDecodeSub": "常駐記憶體",
    "models.gptPrefill": "2,179 至 2,804 tok/s",
    "models.gptPrefillSub": "1K 至 8K 提示詞",
    "models.inkDecode": "24.8 至 25.0 tok/s",
    "models.inkDecodeSub": "6 GB 快取",
    "models.inkPrefillSub": "2.1 秒 / 1K token",
    "models.qwenDecode": "30.5 至 32.0 tok/s",
    "models.qwenDecodeSub": "10 GB 快取 · 6 GB 加成後 25.2",
    "models.qwenPrefillSub": "4.6 秒 / 2.4K token",
    "models.dsDecodeSub": "啟用快取加成 10.0",
    "models.dsPrefillSub": "10.4 秒 / 2K token",
    "models.gemmaDecode": "9.2 至 13.4 tok/s",
    "models.gemmaDecodeSub": "2.3K 上下文 / 寫程式",
    "models.gemmaPrefill": "28 至 31 tok/s",
    "models.gemmaPrefillSub": "3.3 至 5.9 秒 / 輪",
    "models.m5DecodeSub": "8.3 GB 快取 · 開啟快取加成 20.5",
    "models.m5PrefillSub": "7.3 秒 / 1K token",
    "footer.license": "MacInfer · Apache License 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "設計文件",
    "footer.contributing": "參與貢獻",
    "footer.security": "安全性",
    "footer.notices": "第三方聲明"
  },
  html: {
    "hero.proof3DescHtml": "供程式開發助手與 SDK 使用的本機 <code>127.0.0.1:8740</code> 後端",
    "qs.footnoteHtml":
      '也可以不帶參數執行 <code>macinfer pull</code>、<code>macinfer chat</code> 或 <code>macinfer serve</code> 來互動挑選模型。想從原始碼建置？請依照 <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.zh-TW.md" data-repo-path="blob/main/README.zh-TW.md" data-readme-link="true" target="_blank" rel="noopener">README</a> 中的 CMake 步驟操作。',
    "server.leadHtml":
      "<code>macinfer serve</code> 會在 <code>127.0.0.1:8740</code> 啟動僅本機可連線的伺服器，支援三種 API：",
    "bench.leadHtml":
      "測試於配備 24 GB 記憶體的 Apple M5 Pro（規格 307 GB/s，實測 287.8 GB/s）、macOS 27.2.1 與 Xcode 27.3 的 Release 建置上執行。深色條代表目前 MacInfer，灰色條代表舊版建置。可重現腳本位於 <code>bench/</code>。"
  },
  quickstart: {
    step1: {
      title: "1. 安裝 MacInfer",
      desc: "使用 Homebrew 安裝 macinfer 與 macinfer-repack"
    },
    models: {
      inkling: [
        {
          title: "2. 下載 Inkling-2-Mini（20 GB）",
          desc: "pull 會從 Hugging Face 下載官方權重，比對所有校驗碼，並將路由專家重新打包到 ~/.macinfer/models"
        },
        {
          title: "3. 開始對話",
          desc: "在終端機中跨多輪保留對話狀態"
        }
      ],
      mistral5: [
        {
          title: "2. 下載 Mistral 5 Nano（63.3 GB）",
          desc: "pull 會從 Hugging Face 下載官方 MXFP4 與 BF16 權重，略過視覺與 MTP 權重，並重新打包 57.9 GB 文字權重。"
        },
        {
          title: "3. 開始對話",
          desc: "使用 Tekken v15 分詞器、自動快取估算與動態記憶體監視。加上 --effort off 可直接回答而不輸出推理過程。"
        }
      ],
      gemma4: [
        {
          title: "2. 下載 Gemma 4 26B-A4B（51.6 GB）",
          desc: "pull 會從 Hugging Face 下載官方 BF16 權重，驗證每個檔案，略過視覺模組，並重新打包 50.5 GB 文字權重。"
        },
        {
          title: "3. 開始對話",
          desc: "使用分段 KV 注意力、自動快取估算與動態記憶體監視。加上 --effort high 可啟用思考模式。"
        }
      ],
      gptoss: [
        {
          title: "2. 下載 gpt-oss-20b（14 GB）",
          desc: "pull 僅下載 MacInfer 會讀取的 MXFP4 與 BF16 檔案（41.3 GB 中的 13.8 GB），驗證校驗碼並重新打包"
        },
        {
          title: "3. 生成文字",
          desc: "預設於 GPU 上執行。在 16 GB Mac 上可加上 --cache-gb 4，或加上 --cpu 使用 CPU 運算。"
        }
      ],
      qwen: [
        {
          title: "2. 下載 Qwen4-35B-A3B-FP8（60 GB）",
          desc: "pull 會從 Hugging Face 下載官方 FP8 版本，比對全部校驗碼並重新打包。打包檔案佔用 58.5 GB SSD 空間。MacInfer 絕不量化權重，因此拒絕 BF16 版本。"
        },
        {
          title: "3. 開始對話",
          desc: "使用自動快取估算與記憶體監視。加上 --cache-bonus 0.32 可在較小快取下減少 SSD 讀取，或加上 --effort off 取得不含推理過程的回答。"
        }
      ],
      deepseek: [
        {
          title: "2. 下載 DeepSeek-V4-Flash-0731（167 GB）",
          desc: "pull 會先確認 SSD 有足夠空間容納下載檔與 156 GB 打包檔。若下載中斷，再次執行即可續傳。"
        },
        {
          title: "3. 開始對話",
          desc: "使用自動快取估算、記憶體監視與 --cache-bonus 0.32（設為 0 使用精確路由）"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "解碼速度",
          sub: "模型撰寫回答時每秒輸出的 token 數",
          bars: [
            "gpt-oss-20b（全部專家常駐記憶體）",
            "Inkling-2-Mini（固定 6 GB 快取）",
            "Inkling-2-Mini（8 GB 快取，31.2K 上下文）",
            "Qwen4-35B-A3B（10 GB 快取）",
            "Qwen4-35B-A3B（6 GB 快取，快取加成 0.32，2.4K 提示詞）",
            "Qwen4-35B-A3B（6 GB 快取，精確路由，2.4K 提示詞）",
            "Mistral 5 Nano（8.3 GB 快取，精確路由）",
            "Gemma 4 26B-A4B（自動快取，預熱後寫程式輪次）",
            "DeepSeek-V4-Flash（8 GB 快取，快取加成 0.32）",
            "Gemma 4 26B-A4B（自動快取，2.3K 上下文，分段 KV）",
            "DeepSeek-V4-Flash（8 GB 快取，精確路由）"
          ]
        },
        {
          title: "提示詞速度（預填充）",
          sub: "模型讀取整段提示詞時每秒處理的 token 數",
          bars: [
            "gpt-oss-20b（全部專家常駐記憶體，1,024-token 提示詞）",
            "gpt-oss-20b（全部專家常駐記憶體，2,048-token 提示詞）",
            "gpt-oss-20b（全部專家常駐記憶體，8,192-token 提示詞）",
            "Inkling-2-Mini（8 GB 快取，1,024-token 提示詞）",
            "Qwen4-35B-A3B（6 GB 快取，2,423-token 提示詞）",
            "DeepSeek-V4-Flash（8 GB 快取，2,048-token 提示詞）",
            "Mistral 5 Nano（8.3 GB 快取，1,016-token 提示詞）"
          ]
        }
      ],
      footnote: "gpt-oss-20b 可完整放進記憶體。其餘模型從 SSD 串流專家到快取中。"
    },
    streaming: {
      groups: [
        {
          title: "DeepSeek-V4-Flash 各建置版本解碼速度",
          sub: "在 24 GB 記憶體上從 SSD 串流官方 156 GB 打包模型的每秒 token 數",
          bars: [
            "快取感知路由（快取加成 0.32，寫程式提示詞）",
            "精確路由（預取、單一快取池、提前編碼）",
            "平行核心（導入預取前）",
            "首個 GPU 串流建置（8 GB 快取）"
          ]
        },
        {
          title: "同時開啟日常應用程式時的 Inkling-2-Mini 解碼速度",
          sub: "其他應用程式施加記憶體壓力時，3 輪測試的每秒 token 中位數",
          bars: [
            "Inkling-2-Mini（開啟記憶體監視）",
            "Inkling-2-Mini（關閉記憶體監視）"
          ]
        },
        {
          title: "DeepSeek-V4-Flash 路由品質",
          sub: "100 道品質測試題中的正確回答數",
          bars: [
            "DeepSeek-V4-Flash（快取加成 0.32）",
            "DeepSeek-V4-Flash（精確路由，BF16 KV 快取）"
          ]
        }
      ],
      footnote: "選用的 84 MB DeepSeek-V4 猜測預測器可減少 17% 至 20% 的 SSD 讀取，並讓解碼提速 6.8% 至 6.9%。"
    }
  }
};
