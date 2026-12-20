<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="최신 릴리스"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 라이선스"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 이상">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="후원하기"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · 한국어 · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer는 Mac에서 대형 오픈 언어 모델을 로컬로 실행합니다. 클라우드 서비스도 계정도 필요 없으며, 프롬프트는 항상 내 컴퓨터 안에 남습니다.

MacInfer는 mixture-of-experts(전문가 혼합) 모델을 위해 만들어졌습니다. 이 모델은 지식을 엑스퍼트(expert)라는 여러 작은 부분으로 나눕니다. 토큰(단어 또는 단어의 일부) 하나를 생성할 때는 그중 몇 개의 엑스퍼트만 사용합니다. MacInfer는 자주 쓰이는 엑스퍼트를 RAM에 유지합니다. 모델이 다른 엑스퍼트를 필요로 하면 SSD에서 읽어 옵니다. 덕분에 Mac이 탑재한 메모리보다 훨씬 큰 모델을 실행할 수 있습니다.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B가 mixture-of-experts 모델을 설명한 뒤, 자신의 NumPy 코드를 PyTorch로 다시 작성합니다. M5 Pro와 24 GB RAM이 탑재된 Mac에서 실시간으로 실행됩니다. 첫 번째 응답은 엑스퍼트 캐시가 비어 있는 상태에서 초당 10토큰으로 시작하고, 두 번째 응답은 초당 17토큰에 도달합니다.

## 시작하기

M2 이상 Apple silicon이 탑재된 Mac과 macOS 27.2 이상이 필요합니다.

1. Homebrew로 MacInfer를 설치합니다.

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Qwen4-35B-A3B를 다운로드합니다. 이 명령은 모든 파일을 검증하고 MacInfer용으로 모델을 준비합니다. 약 120 GB의 SSD 여유 공간이 필요합니다.

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. 채팅을 시작합니다.

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

인자 없이 `macinfer pull`이나 `macinfer chat`을 실행하면 Mac에서 대화형으로 모델을 선택할 수 있습니다. 선택 화면이 RAM과 SSD 여유 공간을 함께 확인합니다.

## MacInfer를 선택하는 이유

토큰당 비용이 전혀 들지 않으며, 프롬프트는 내 컴퓨터 밖으로 나가지 않습니다.

- 일반 Mac에서 대형 모델 실행. 24 GB RAM의 MacBook Pro에서 156 GB 크기의 DeepSeek-V4-Flash를 초당 7.7토큰으로 실행합니다.
- 공식 가중치 그대로 사용. MacInfer는 모델 제작사가 공개한 파일을 더 작은 숫자 형식으로 변환하지 않고 그대로 실행합니다.
- 데이터가 Mac 안에 머뭅니다. 계정이 필요 없고, 로컬 서버는 이 Mac의 연결만 허용하며, MacInfer는 어떠한 원격 측정 데이터도 전송하지 않습니다. 네트워크는 모델을 다운로드할 때만 사용합니다.
- 쾌적하게 유지되는 Mac. 다른 앱이 메모리를 필요로 하면 MacInfer가 RAM을 macOS에 반환합니다.
- 익숙한 도구와 함께 사용. Claude Code, Codex, fx, OpenCode, Pi, Zed 같은 코딩 에이전트가 로컬 서버를 통해 모델을 사용할 수 있습니다.

## 모델

MacInfer는 현재 일곱 가지 오픈 모델 패밀리를 실행합니다. 설치 과정에서는 각 모델 크기의 약 두 배에 해당하는 SSD 여유 공간이 필요합니다. 앞의 여섯 모델은 24 GB Mac에서 실행됩니다.

- Thinking Machines의 Inkling-2-Mini(20 GB)는 작고 빨라 코딩 에이전트에 적합합니다.
- Qwen의 Qwen4-35B-A3B(59 GB)는 SSD 스트리밍이 잘 동작하는 코딩 모델입니다.
- Mistral AI의 Mistral 5 Nano(58 GB)는 SSD에서 스트리밍되는 95B 하이브리드 모델입니다.
- Google의 Gemma 4 26B-A4B(51 GB)는 SSD에서 스트리밍되는 범용 모델입니다.
- DeepSeek의 DeepSeek-V4-Flash(156 GB)는 SSD에서 스트리밍되는 284B 모델입니다.
- OpenAI의 gpt-oss-20b(14 GB)는 RAM에 완전히 들어가며 단일 프롬프트에 빠르게 응답합니다.
- Mistral AI의 Mistral 5 Flash(248 GB)는 64 GB 이상 RAM이 있는 Mac에서 가장 잘 동작합니다.
- Zhipu AI의 GLM-5.3-Flash(320 GB)는 128 GB 이상 RAM이 있는 Mac에서 가장 잘 동작합니다.

추가 예정인 모델 패밀리는 [추적 이슈](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel)에서 확인할 수 있습니다. 정확한 크기, 가중치 형식, 속도는 [사용자 가이드](docs/usage.md)를 참고하세요.

## 코딩 에이전트에서 MacInfer 사용하기

`macinfer serve`는 `http://127.0.0.1:8740`에서 로컬 서버를 시작합니다. Anthropic Messages API와 OpenAI Chat Completions 및 Responses API를 지원합니다.

1. 모델 이름 또는 폴더를 지정해 서버를 시작합니다.

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   인자 없이 `macinfer serve`를 실행하면 모델을 대화형으로 고르고 코딩 에이전트용 복사 가능한 설정 스니펫을 바로 출력할 수 있습니다. `--api-key-file` 없이 실행하면 서버는 `macinfer`처럼 아무 API 키나 허용합니다. 이 Mac에서만 연결할 수 있습니다.

2. 코딩 에이전트를 연결합니다. 두 번째 터미널 창에서 Claude Code를 시작하려면 다음을 실행하세요.

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. 다른 코딩 에이전트를 사용하려면 아래 표의 기본 URL과 설정 파일을 사용하세요. 각 링크에서 전체 설정 예제를 볼 수 있습니다.

| 코딩 에이전트 | 상태 | 기본 URL | 설정 |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | 테스트됨 | `http://127.0.0.1:8740` | 셸 변수 (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | 테스트됨 | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | 테스트됨 | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | 테스트됨 | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | 테스트됨 | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | 테스트됨 | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | 문서화됨 | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | 문서화됨 | `http://127.0.0.1:8740` | Zed `settings.json` |

복사해서 바로 쓸 수 있는 설정 파일은 [docs/coding-agents.md](docs/coding-agents.md)에서, API 키 설정과 직접 `curl` 예제는 [사용자 가이드](docs/usage.md#local-api-server)에서 확인하세요.

## 기여하기

MacInfer는 오픈 소스이며 모든 기여를 환영합니다. 다음에서 시작해 볼 수 있습니다.

- 새 모델 패밀리 포팅. 각 [추적 이슈](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel)는 한 사람이 완료할 수 있는 단계로 나뉘어 있습니다.
- Mac에서 `macinfer bench`를 실행하고 결과를 [벤치마크 토론](https://github.com/macinfer/macinfer/discussions/14)에 공유하기.
- 사용하는 코딩 에이전트와 함께 MacInfer를 시험해 보고 잘 동작하는 점과 안 되는 점을 제보하기.

풀 리퀘스트를 열기 전에 [CONTRIBUTING.md](CONTRIBUTING.md)를 읽어 주세요. AI 도구를 사용한다면 [AI 사용 정책](AI_POLICY.md)도 함께 읽어 주세요.

MacInfer가 도움이 되었다면 [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe)에서 개발을 후원할 수 있습니다.

## 더 알아보기

- [프로젝트 페이지](https://macinfer.github.io/macinfer/?lang=ko)에서 개요와 Mac 사양에 맞춰 모델을 계산해 주는 계산기를 확인할 수 있습니다.
- [사용자 가이드](docs/usage.md)는 모든 명령, 서버, 메모리 사용량, 소스에서 빌드하는 방법을 설명합니다.
- [설계 문서](docs/design.md)와 [의사결정 기록(ADR)](docs/adr/)은 엔진의 동작 원리를 설명합니다.
- 보안 문제 제보 방법은 [SECURITY.md](SECURITY.md)에, 커뮤니티 규칙은 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)에 나와 있습니다.
- MacInfer는 [Apache License 2.0](LICENSE)을 따릅니다. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에는 업스트림 코드, 테스트 데이터, 빌드 의존성이 정리되어 있습니다.
