"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["zh-CN"] = {
  metaDescription:
    "在你的 Mac 上运行前沿混合专家模型。常用专家常驻内存，其余从 NVMe SSD 流式读取，并在本地提供 Anthropic 和 OpenAI API。",
  strings: {
    "nav.homeLabel": "MacInfer 主页",
    "nav.primaryLabel": "主导航",
    "nav.mobileLabel": "移动端导航",
    "nav.langLabel": "语言",
    "nav.quickstart": "快速开始",
    "nav.apis": "API",
    "nav.calculator": "配置计算器",
    "nav.benchmarks": "基准测试",
    "nav.models": "模型",
    "nav.docs": "文档",
    "nav.github": "GitHub",
    "nav.menu": "菜单",
    "nav.close": "关闭",
    "ui.copy": "复制",
    "ui.copied": "已复制",
    "hero.title": "在你的 Mac 上运行前沿 MoE 模型",
    "hero.lead":
      "将常用专家保留在统一内存中，其余专家从 NVMe SSD 流式读取，直接运行未经改动的官方权重。无需云端 API，不重新量化，且专家缓存会在其他应用需要内存时主动归还 RAM。",
    "hero.ctaStart": "快速开始",
    "hero.ctaSize": "评估你的 Mac",
    "hero.proof1Val": "24 GB 内存跑 284B",
    "hero.proof1Desc": "DeepSeek-V4-Flash（156 GB）精确路由 7.7 tok/s，缓存感知路由 10.0 tok/s",
    "hero.proof2Val": "零重新量化",
    "hero.proof2Desc": "官方 4-bit 与 8-bit 权重逐字节校验一致",
    "hero.proof3Val": "Anthropic 与 OpenAI API",
    "hero.tabChat": "终端对话",
    "hero.tabServe": "本地 API 服务器",
    "hero.tabRepack": "准备模型",
    "qs.title": "快速开始",
    "server.title": "面向编程助手与应用的本地 API",
    "server.colApi": "API",
    "server.colRoute": "路由",
    "server.colUsedBy": "适用工具",
    "server.usedOpenai": "fx 及基于 OpenAI SDK 构建的应用",
    "server.codeTitle": "启动 Qwen4-35B-A3B 服务并发送一次请求",
    "why.title": "为什么选择 MacInfer",
    "why.lead": "MacInfer 在你的 Mac 上本地运行大型开源模型。无需按 token 付费，提示词永远不会离开你的电脑。",
    "why.colCap": "能力",
    "why.colEngine": "MacInfer",
    "why.r1Title": "超越内存容量的 MoE 模型",
    "why.r1Desc": "通过前瞻预取从 NVMe SSD 流式加载冷专家。DeepSeek-V4-Flash（156 GB）在 24 GB 内存上解码速度达 7.7 tok/s。",
    "why.r2Title": "官方原始权重",
    "why.r2Desc": "原样运行 MXFP4、NVFP4、MXFP8、FP8 和 BF16。重打包过程不会改动任何一个数值。",
    "why.r3Title": "数据留在你的 Mac 上",
    "why.r3Desc": "无需账号，没有遥测。本地服务器仅接受本机连接，只有下载模型时会联网。",
    "why.r4Title": "内存紧张时仍保持流畅",
    "why.r4Desc": "内存监视器会将 512 MiB 到 1.4 GB 的缓存块归还给 macOS",
    "why.r5Title": "无缝接入代理工作流",
    "why.r5Desc": "本地 Anthropic 与 OpenAI API，支持内存 + SSD 提示词复用",
    "calc.title": "Mac 容量计算器",
    "calc.lead": "选择芯片、统一内存容量和模型，估算自动专家缓存大小和推荐命令",
    "calc.chip": "芯片",
    "calc.ram": "统一内存",
    "calc.model": "模型",
    "calc.legendFixed": "固定权重 + 状态：",
    "calc.legendCache": "专家缓存：",
    "calc.legendOs": "macOS + 余量：",
    "calc.kvExperts": "常驻内存专家比例",
    "calc.kvBw": "内存带宽",
    "calc.kvDisk": "SSD 重打包大小",
    "calc.kvCommands": "支持命令",
    "calc.verdictLow": "在 {ram} GB 内存上，固定权重（{fixed} GB）留给专家的空间较少",
    "calc.verdictFull": "在 {ram} GB 统一内存上所有专家均可完全常驻。预热后零 SSD 读取。",
    "calc.verdictGptOss16": "在 16 GB Mac 上传入 --cache-gb 4，为 macOS 和其他应用留出内存，同时从 SSD 流式加载冷专家",
    "calc.verdictStream": "约 {pct}% 的专家常驻内存，其余冷专家从 SSD 流式加载",
    "bench.title": "基准测试",
    "bench.tabModels": "模型",
    "bench.tabStreaming": "流式加载与内存监视",
    "models.title": "支持的模型",
    "models.lead": "七个开源权重 MoE 模型家族，直接运行官方权重进行文本生成",
    "models.colModel": "模型",
    "models.colParams": "参数量",
    "models.colFormats": "格式",
    "models.colRepack": "重打包体积",
    "models.colDecode": "解码速度（M5 Pro 24 GB）",
    "models.colPrefill": "预填充速度",
    "models.gptDecode": "65 至 67 tok/s",
    "models.gptDecodeSub": "常驻内存",
    "models.gptPrefill": "2,179 至 2,804 tok/s",
    "models.gptPrefillSub": "1K 至 8K 提示词",
    "models.inkDecode": "24.8 至 25.0 tok/s",
    "models.inkDecodeSub": "6 GB 缓存",
    "models.inkPrefillSub": "2.1 秒 / 1K token",
    "models.qwenDecode": "30.5 至 32.0 tok/s",
    "models.qwenDecodeSub": "10 GB 缓存 · 6 GB 加成后 25.2",
    "models.qwenPrefillSub": "4.6 秒 / 2.4K token",
    "models.dsDecodeSub": "启用缓存加成 10.0",
    "models.dsPrefillSub": "10.4 秒 / 2K token",
    "models.gemmaDecode": "9.2 至 13.4 tok/s",
    "models.gemmaDecodeSub": "2.3K 上下文 / 编程",
    "models.gemmaPrefill": "28 至 31 tok/s",
    "models.gemmaPrefillSub": "3.3 至 5.9 秒 / 轮",
    "models.m5DecodeSub": "8.3 GB 缓存 · 开启缓存加成 20.5",
    "models.m5PrefillSub": "7.3 秒 / 1K token",
    "footer.license": "MacInfer · Apache License 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "设计文档",
    "footer.contributing": "参与贡献",
    "footer.security": "安全说明",
    "footer.notices": "第三方声明"
  },
  html: {
    "hero.proof3DescHtml": "面向编程助手和 SDK 的本地 <code>127.0.0.1:8740</code> 后端",
    "qs.footnoteHtml":
      '也可以不带参数运行 <code>macinfer pull</code>、<code>macinfer chat</code> 或 <code>macinfer serve</code> 来交互式选择模型。想从源码构建？请参考 <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.zh-CN.md" data-repo-path="blob/main/README.zh-CN.md" data-readme-link="true" target="_blank" rel="noopener">README</a> 中的 CMake 说明。',
    "server.leadHtml":
      "<code>macinfer serve</code> 会在 <code>127.0.0.1:8740</code> 启动仅本机可访问的服务器，支持三种 API：",
    "bench.leadHtml":
      "测试基于配备 24 GB 内存的 Apple M5 Pro（标称 307 GB/s，实测 287.8 GB/s）、macOS 27.2.1 与 Xcode 27.3 的 Release 构建。深色柱代表当前 MacInfer，灰色柱代表早期版本。可复现脚本位于 <code>bench/</code>。"
  },
  quickstart: {
    step1: {
      title: "1. 安装 MacInfer",
      desc: "使用 Homebrew 安装 macinfer 和 macinfer-repack"
    },
    models: {
      inkling: [
        {
          title: "2. 下载 Inkling-2-Mini（20 GB）",
          desc: "pull 会从 Hugging Face 下载官方权重，比对全部校验和，并将路由专家重打包到 ~/.macinfer/models"
        },
        {
          title: "3. 开始对话",
          desc: "在终端中跨多轮保持对话上下文"
        }
      ],
      mistral5: [
        {
          title: "2. 下载 Mistral 5 Nano（63.3 GB）",
          desc: "pull 会从 Hugging Face 下载官方 MXFP4 与 BF16 权重，跳过视觉和 MTP 权重，并重打包 57.9 GB 文本权重。"
        },
        {
          title: "3. 开始对话",
          desc: "使用 Tekken v15 分词器、自动缓存估算和动态内存监视。传入 --effort off 可直接回答而不输出推理过程。"
        }
      ],
      gemma4: [
        {
          title: "2. 下载 Gemma 4 26B-A4B（51.6 GB）",
          desc: "pull 会从 Hugging Face 下载官方 BF16 权重，校验每个文件，跳过视觉塔，并重打包 50.5 GB 文本权重。"
        },
        {
          title: "3. 开始对话",
          desc: "使用分段 KV 注意力、自动缓存估算和动态内存监视。传入 --effort high 可开启思考模式。"
        }
      ],
      gptoss: [
        {
          title: "2. 下载 gpt-oss-20b（14 GB）",
          desc: "pull 仅下载 MacInfer 需要读取的 MXFP4 和 BF16 文件（41.3 GB 中的 13.8 GB），校验后重打包"
        },
        {
          title: "3. 生成文本",
          desc: "默认在 GPU 上运行。在 16 GB Mac 上可添加 --cache-gb 4，或使用 --cpu 进行 CPU 计算。"
        }
      ],
      qwen: [
        {
          title: "2. 下载 Qwen4-35B-A3B-FP8（60 GB）",
          desc: "pull 会从 Hugging Face 下载官方 FP8 版本，校验全部文件并重打包。重打包占用 58.5 GB SSD 空间。MacInfer 不会量化权重，因此拒绝 BF16 版本。"
        },
        {
          title: "3. 开始对话",
          desc: "使用自动缓存估算和内存监视。传入 --cache-bonus 0.32 可在较小缓存下减少 SSD 读取，或传入 --effort off 获取不带推理过程的回答。"
        }
      ],
      deepseek: [
        {
          title: "2. 下载 DeepSeek-V4-Flash-0731（167 GB）",
          desc: "pull 会先确认 SSD 有足够空间容纳下载和 156 GB 重打包文件。若下载中断，重新运行即可断点续传。"
        },
        {
          title: "3. 开始对话",
          desc: "默认启用自动缓存估算、内存监视和 --cache-bonus 0.32（设为 0 使用精确路由）"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "解码速度",
          sub: "模型输出回答时每秒生成的 token 数",
          bars: [
            "gpt-oss-20b（全部专家常驻内存）",
            "Inkling-2-Mini（固定 6 GB 缓存）",
            "Inkling-2-Mini（8 GB 缓存，31.2K 上下文）",
            "Qwen4-35B-A3B（10 GB 缓存）",
            "Qwen4-35B-A3B（6 GB 缓存，缓存加成 0.32，2.4K 提示词）",
            "Qwen4-35B-A3B（6 GB 缓存，精确路由，2.4K 提示词）",
            "Mistral 5 Nano（8.3 GB 缓存，精确路由）",
            "Gemma 4 26B-A4B（自动缓存，预热后编程轮次）",
            "DeepSeek-V4-Flash（8 GB 缓存，缓存加成 0.32）",
            "Gemma 4 26B-A4B（自动缓存，2.3K 上下文，分段 KV）",
            "DeepSeek-V4-Flash（8 GB 缓存，精确路由）"
          ]
        },
        {
          title: "提示词速度（预填充）",
          sub: "模型读取完整提示词时每秒处理的 token 数",
          bars: [
            "gpt-oss-20b（全部专家常驻内存，1,024-token 提示词）",
            "gpt-oss-20b（全部专家常驻内存，2,048-token 提示词）",
            "gpt-oss-20b（全部专家常驻内存，8,192-token 提示词）",
            "Inkling-2-Mini（8 GB 缓存，1,024-token 提示词）",
            "Qwen4-35B-A3B（6 GB 缓存，2,423-token 提示词）",
            "DeepSeek-V4-Flash（8 GB 缓存，2,048-token 提示词）",
            "Mistral 5 Nano（8.3 GB 缓存，1,016-token 提示词）"
          ]
        }
      ],
      footnote: "gpt-oss-20b 可完全放入内存。其余模型将专家从 SSD 流式加载至缓存。"
    },
    streaming: {
      groups: [
        {
          title: "DeepSeek-V4-Flash 各构建版本解码速度",
          sub: "在 24 GB 内存上从 SSD 流式读取官方 156 GB 重打包模型的每秒 token 数",
          bars: [
            "缓存感知路由（缓存加成 0.32，编程提示词）",
            "精确路由（预取、单缓存池、提前编码）",
            "并行内核（引入预取前）",
            "首个 GPU 流式构建（8 GB 缓存）"
          ]
        },
        {
          title: "日常应用同时打开时的 Inkling-2-Mini 解码速度",
          sub: "其他应用带来内存压力时，3 轮测试的每秒 token 中位数",
          bars: [
            "Inkling-2-Mini（开启内存监视）",
            "Inkling-2-Mini（关闭内存监视）"
          ]
        },
        {
          title: "DeepSeek-V4-Flash 路由质量",
          sub: "100 道质量评估题中的正确回答数",
          bars: [
            "DeepSeek-V4-Flash（缓存加成 0.32）",
            "DeepSeek-V4-Flash（精确路由，BF16 KV 缓存）"
          ]
        }
      ],
      footnote: "可选的 84 MB DeepSeek-V4 猜测预测器可减少 17% 至 20% 的 SSD 读取，并将解码提速 6.8% 至 6.9%。"
    }
  }
};
