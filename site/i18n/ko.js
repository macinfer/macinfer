"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["ko"] = {
  metaDescription:
    "Mac에서 프런티어 mixture-of-experts 모델을 실행하세요. 자주 쓰는 엑스퍼트는 RAM에 유지하고 나머지는 NVMe SSD에서 스트리밍하며, Anthropic과 OpenAI API를 로컬로 제공합니다.",
  strings: {
    "nav.homeLabel": "MacInfer 홈",
    "nav.primaryLabel": "주 탐색",
    "nav.mobileLabel": "모바일 탐색",
    "nav.langLabel": "언어",
    "nav.quickstart": "빠른 시작",
    "nav.apis": "API",
    "nav.calculator": "계산기",
    "nav.benchmarks": "벤치마크",
    "nav.models": "모델",
    "nav.docs": "문서",
    "nav.github": "GitHub",
    "nav.menu": "메뉴",
    "nav.close": "닫기",
    "ui.copy": "복사",
    "ui.copied": "복사됨",
    "hero.title": "Mac에서 프런티어 MoE 모델을 실행하세요",
    "hero.lead":
      "자주 쓰는 엑스퍼트는 통합 RAM에 유지하고 나머지는 NVMe SSD에서 스트리밍하며, 공식 체크포인트를 손대지 않고 그대로 실행합니다. 클라우드 API도 재양자화도 없으며, 다른 앱이 메모리를 필요로 하면 엑스퍼트 캐시가 RAM을 반환합니다.",
    "hero.ctaStart": "시작하기",
    "hero.ctaSize": "내 Mac 계산하기",
    "hero.proof1Val": "24 GB RAM에서 284B",
    "hero.proof1Desc": "DeepSeek-V4-Flash(156 GB) 정확 라우팅 7.7 tok/s, 캐시 인식 라우팅 10.0 tok/s",
    "hero.proof2Val": "재양자화 없음",
    "hero.proof2Desc": "공식 4비트 및 8비트 체크포인트를 바이트 단위로 검증",
    "hero.proof3Val": "Anthropic 및 OpenAI API",
    "hero.tabChat": "터미널 채팅",
    "hero.tabServe": "로컬 API 서버",
    "hero.tabRepack": "모델 준비",
    "qs.title": "빠른 시작",
    "server.title": "코딩 에이전트와 앱을 위한 로컬 API",
    "server.colApi": "API",
    "server.colRoute": "경로",
    "server.colUsedBy": "사용 도구",
    "server.usedOpenai": "fx, OpenAI SDK 기반 앱",
    "server.codeTitle": "Qwen4-35B-A3B 서버를 띄우고 요청 하나 보내기",
    "why.title": "MacInfer를 선택하는 이유",
    "why.lead": "MacInfer는 Mac에서 대형 오픈 모델을 실행합니다. 토큰당 비용이 없으며 프롬프트는 내 컴퓨터를 떠나지 않습니다.",
    "why.colCap": "기능",
    "why.colEngine": "MacInfer",
    "why.r1Title": "RAM보다 큰 MoE 모델",
    "why.r1Desc": "선행 프리페치로 콜드 엑스퍼트를 NVMe SSD에서 스트리밍합니다. DeepSeek-V4-Flash(156 GB)가 24 GB에서 7.7 tok/s로 디코딩됩니다.",
    "why.r2Title": "공식 체크포인트 가중치",
    "why.r2Desc": "MXFP4, NVFP4, MXFP8, FP8, BF16을 그대로 실행합니다. 리팩 과정에서 단 하나의 값도 바꾸지 않습니다.",
    "why.r3Title": "데이터는 Mac 안에 머뭅니다",
    "why.r3Desc": "계정도 원격 측정도 없습니다. 로컬 서버는 이 Mac의 연결만 받으며, 모델 다운로드 외에는 네트워크를 쓰지 않습니다.",
    "why.r4Title": "메모리 압박 속에서도 쾌적한 Mac",
    "why.r4Desc": "메모리 감시기가 512 MiB에서 1.4 GB 캐시 블록을 macOS에 반환합니다",
    "why.r5Title": "에이전트 워크플로 통합",
    "why.r5Desc": "RAM + SSD 프롬프트 재사용을 지원하는 로컬 Anthropic 및 OpenAI API",
    "calc.title": "Mac 용량 계산기",
    "calc.lead": "칩, 통합 RAM 크기, 모델을 선택해 자동 엑스퍼트 캐시와 권장 명령을 계산해 보세요",
    "calc.chip": "칩",
    "calc.ram": "통합 RAM",
    "calc.model": "모델",
    "calc.legendFixed": "고정 가중치 + 상태:",
    "calc.legendCache": "엑스퍼트 캐시:",
    "calc.legendOs": "macOS + 여유분:",
    "calc.kvExperts": "RAM 상주 엑스퍼트",
    "calc.kvBw": "RAM 대역폭",
    "calc.kvDisk": "SSD 리팩 크기",
    "calc.kvCommands": "명령",
    "calc.verdictLow": "{ram} GB에서는 고정 가중치({fixed} GB) 때문에 엑스퍼트용 RAM이 적게 남습니다",
    "calc.verdictFull": "{ram} GB 통합 RAM에 모든 엑스퍼트가 들어갑니다. 워밍업 후 SSD 읽기가 없습니다.",
    "calc.verdictGptOss16": "16 GB Mac에서는 --cache-gb 4를 전달해 macOS와 다른 앱용 RAM을 남기고 콜드 엑스퍼트를 SSD에서 스트리밍하세요",
    "calc.verdictStream": "약 {pct}%의 엑스퍼트가 RAM에 상주하며, 콜드 엑스퍼트는 SSD에서 스트리밍됩니다",
    "bench.title": "벤치마크",
    "bench.tabModels": "모델",
    "bench.tabStreaming": "스트리밍과 메모리 감시",
    "models.title": "지원 모델",
    "models.lead": "공식 체크포인트로 텍스트 생성을 실행하는 일곱 가지 오픈 웨이트 MoE 패밀리",
    "models.colModel": "모델",
    "models.colParams": "파라미터",
    "models.colFormats": "형식",
    "models.colRepack": "리팩 크기",
    "models.colDecode": "디코드 (M5 Pro 24 GB)",
    "models.colPrefill": "프리필",
    "models.gptDecode": "65 ~ 67 tok/s",
    "models.gptDecodeSub": "RAM 상주",
    "models.gptPrefill": "2,179 ~ 2,804 tok/s",
    "models.gptPrefillSub": "1K ~ 8K 프롬프트",
    "models.inkDecode": "24.8 ~ 25.0 tok/s",
    "models.inkDecodeSub": "6 GB 캐시",
    "models.inkPrefillSub": "2.1초 / 1K 토큰",
    "models.qwenDecode": "30.5 ~ 32.0 tok/s",
    "models.qwenDecodeSub": "10 GB 캐시 · 6 GB 보너스 적용 25.2",
    "models.qwenPrefillSub": "4.6초 / 2.4K 토큰",
    "models.dsDecodeSub": "캐시 보너스 적용 10.0",
    "models.dsPrefillSub": "10.4초 / 2K 토큰",
    "models.gemmaDecode": "9.2 ~ 13.4 tok/s",
    "models.gemmaDecodeSub": "2.3K 컨텍스트 / 코딩",
    "models.gemmaPrefill": "28 ~ 31 tok/s",
    "models.gemmaPrefillSub": "3.3 ~ 5.9초 / 턴",
    "models.m5DecodeSub": "8.3 GB 캐시 · 캐시 보너스 시 20.5",
    "models.m5PrefillSub": "7.3초 / 1K 토큰",
    "footer.license": "MacInfer · Apache License 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "설계",
    "footer.contributing": "기여하기",
    "footer.security": "보안",
    "footer.notices": "고지 사항"
  },
  html: {
    "hero.proof3DescHtml": "코딩 에이전트와 SDK를 위한 로컬 <code>127.0.0.1:8740</code> 백엔드",
    "qs.footnoteHtml":
      '또는 인자 없이 <code>macinfer pull</code>, <code>macinfer chat</code>, <code>macinfer serve</code>를 실행해 대화형으로 모델을 고를 수 있습니다. 소스에서 직접 빌드하고 싶다면 <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.ko.md" data-repo-path="blob/main/README.ko.md" data-readme-link="true" target="_blank" rel="noopener">README</a>의 CMake 안내를 따라 하세요.',
    "server.leadHtml":
      "<code>macinfer serve</code>는 이 Mac에서만 접근할 수 있는 서버를 <code>127.0.0.1:8740</code>에서 실행합니다. 세 가지 API를 지원합니다:",
    "bench.leadHtml":
      "24 GB RAM Apple M5 Pro(스펙 307 GB/s, 실측 287.8 GB/s), macOS 27.2.1, Xcode 27.3의 릴리스 빌드 결과입니다. 어두운 막대는 현재 MacInfer, 회색 막대는 이전 빌드입니다. 재현 스크립트는 <code>bench/</code>에 있습니다."
  },
  quickstart: {
    step1: {
      title: "1. MacInfer 설치",
      desc: "Homebrew로 macinfer와 macinfer-repack을 설치합니다"
    },
    models: {
      inkling: [
        {
          title: "2. Inkling-2-Mini(20 GB) 다운로드",
          desc: "pull은 Hugging Face에서 공식 체크포인트를 받아 모든 체크섬을 검증하고 라우팅 엑스퍼트를 ~/.macinfer/models에 리팩합니다"
        },
        {
          title: "3. 채팅 시작",
          desc: "터미널에서 여러 턴에 걸쳐 대화 상태를 유지합니다"
        }
      ],
      mistral5: [
        {
          title: "2. Mistral 5 Nano(63.3 GB) 다운로드",
          desc: "pull은 Hugging Face에서 공식 MXFP4 및 BF16 체크포인트를 받아 비전과 MTP 가중치를 제외한 57.9 GB 텍스트 가중치를 리팩합니다."
        },
        {
          title: "3. 채팅 시작",
          desc: "Tekken v15 토크나이저, 자동 캐시 크기 조정, 동적 메모리 감시를 사용합니다. 추론 없이 답하려면 --effort off를 전달하세요."
        }
      ],
      gemma4: [
        {
          title: "2. Gemma 4 26B-A4B(51.6 GB) 다운로드",
          desc: "pull은 Hugging Face에서 공식 BF16 체크포인트를 받아 모든 파일을 검사하고 비전 타워를 제외한 50.5 GB 텍스트 가중치를 리팩합니다."
        },
        {
          title: "3. 채팅 시작",
          desc: "split-KV 어텐션, 자동 캐시 크기 조정, 동적 메모리 감시를 사용합니다. 사고 모드에는 --effort high를 전달하세요."
        }
      ],
      gptoss: [
        {
          title: "2. gpt-oss-20b(14 GB) 다운로드",
          desc: "pull은 MacInfer가 읽는 MXFP4 및 BF16 파일만(41.3 GB 중 13.8 GB) 받아 체크섬을 확인하고 리팩합니다"
        },
        {
          title: "3. 텍스트 생성",
          desc: "기본적으로 GPU에서 실행됩니다. 16 GB Mac에서는 --cache-gb 4를, CPU 연산에는 --cpu를 추가하세요."
        }
      ],
      qwen: [
        {
          title: "2. Qwen4-35B-A3B-FP8(60 GB) 다운로드",
          desc: "pull은 Hugging Face에서 공식 FP8 릴리스를 받아 체크섬을 모두 확인하고 리팩합니다. 리팩은 58.5 GB SSD 공간을 사용합니다. MacInfer는 가중치를 양자화하지 않으므로 BF16 릴리스는 거부합니다."
        },
        {
          title: "3. 채팅 시작",
          desc: "자동 캐시 크기 조정과 메모리 감시를 사용합니다. 작은 캐시에서 SSD 읽기를 줄이려면 --cache-bonus 0.32를, 추론 없는 응답은 --effort off를 전달하세요."
        }
      ],
      deepseek: [
        {
          title: "2. DeepSeek-V4-Flash-0731(167 GB) 다운로드",
          desc: "pull은 먼저 SSD에 다운로드와 156 GB 리팩을 위한 여유 공간이 있는지 확인합니다. 다운로드가 중단되어도 명령을 다시 실행하면 이어서 받습니다."
        },
        {
          title: "3. 채팅 시작",
          desc: "자동 캐시 크기 조정, 메모리 감시, --cache-bonus 0.32를 사용합니다(정확 라우팅은 0 전달)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "디코드 속도",
          sub: "모델이 답변을 작성할 때 초당 생성하는 토큰 수",
          bars: [
            "gpt-oss-20b (모든 엑스퍼트 RAM 상주)",
            "Inkling-2-Mini (고정 6 GB 캐시)",
            "Inkling-2-Mini (8 GB 캐시, 31.2K 컨텍스트)",
            "Qwen4-35B-A3B (10 GB 캐시)",
            "Qwen4-35B-A3B (6 GB 캐시, 캐시 보너스 0.32, 2.4K 프롬프트)",
            "Qwen4-35B-A3B (6 GB 캐시, 정확 라우터, 2.4K 프롬프트)",
            "Mistral 5 Nano (8.3 GB 캐시, 정확 라우터)",
            "Gemma 4 26B-A4B (자동 캐시, 워밍업된 코딩 턴)",
            "DeepSeek-V4-Flash (8 GB 캐시, 캐시 보너스 0.32)",
            "Gemma 4 26B-A4B (자동 캐시, 2.3K 컨텍스트, split-KV)",
            "DeepSeek-V4-Flash (8 GB 캐시, 정확 라우터)"
          ]
        },
        {
          title: "프롬프트 속도 (프리필)",
          sub: "모델이 전체 프롬프트를 읽을 때 초당 처리하는 토큰 수",
          bars: [
            "gpt-oss-20b (모든 엑스퍼트 RAM 상주, 1,024토큰 프롬프트)",
            "gpt-oss-20b (모든 엑스퍼트 RAM 상주, 2,048토큰 프롬프트)",
            "gpt-oss-20b (모든 엑스퍼트 RAM 상주, 8,192토큰 프롬프트)",
            "Inkling-2-Mini (8 GB 캐시, 1,024토큰 프롬프트)",
            "Qwen4-35B-A3B (6 GB 캐시, 2,423토큰 프롬프트)",
            "DeepSeek-V4-Flash (8 GB 캐시, 2,048토큰 프롬프트)",
            "Mistral 5 Nano (8.3 GB 캐시, 1,016토큰 프롬프트)"
          ]
        }
      ],
      footnote: "gpt-oss-20b는 RAM에 모두 들어갑니다. 나머지 모델은 SSD에서 캐시로 엑스퍼트를 스트리밍합니다."
    },
    streaming: {
      groups: [
        {
          title: "빌드별 DeepSeek-V4-Flash 디코드 속도",
          sub: "24 GB RAM에서 공식 156 GB 리팩을 SSD 스트리밍할 때의 초당 토큰 수",
          bars: [
            "캐시 인식 라우팅 (캐시 보너스 0.32, 코딩 프롬프트)",
            "정확 라우터 (프리페치, 단일 풀, 선행 인코드)",
            "병렬 커널 (프리페치 이전)",
            "초기 GPU 스트리밍 빌드 (8 GB 캐시)"
          ]
        },
        {
          title: "평소 앱을 띄운 상태의 Inkling-2-Mini 디코드 속도",
          sub: "다른 앱이 RAM에 부하를 줄 때 3회 측정 중앙값(초당 토큰)",
          bars: [
            "Inkling-2-Mini (메모리 감시 켜짐)",
            "Inkling-2-Mini (메모리 감시 꺼짐)"
          ]
        },
        {
          title: "DeepSeek-V4-Flash 라우팅 품질",
          sub: "품질 평가 100문항 중 정답 수",
          bars: [
            "DeepSeek-V4-Flash (캐시 보너스 0.32)",
            "DeepSeek-V4-Flash (정확 라우터, BF16 KV 캐시)"
          ]
        }
      ],
      footnote: "선택 사항인 84 MB DeepSeek-V4 예측기는 SSD 읽기를 17 ~ 20% 줄이고 디코드를 6.8 ~ 6.9% 가속합니다."
    }
  }
};
