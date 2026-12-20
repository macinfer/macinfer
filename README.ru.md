<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Последний релиз"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Лицензия Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 или новее">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Поддержать"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · Русский
</p>

MacInfer запускает крупные открытые языковые модели локально на вашем Mac. Не нужны облачные сервисы и учётные записи, а ваши запросы остаются на вашем компьютере.

MacInfer создан для моделей mixture-of-experts. Такая модель делит свои знания на множество небольших блоков, называемых экспертами. Для каждого токена (слова или части слова) модель использует лишь несколько экспертов. MacInfer держит в оперативной памяти тех экспертов, которых модель вызывает чаще всего. Если модели нужен другой эксперт, MacInfer считывает его с SSD. Так ваш Mac может запускать модель, которая намного больше объёма его памяти.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B объясняет модели mixture-of-experts, а затем переписывает свой код с NumPy на PyTorch. Модель работает в реальном времени на Mac с чипом M5 Pro и 24 ГБ ОЗУ. Первый ответ начинается с пустым кэшем экспертов на скорости 10 токенов в секунду, а второй достигает 17.

## Быстрый старт

Вам нужен Mac на базе Apple silicon, M2 или новее, и macOS 27.2 или новее.

1. Установите MacInfer через Homebrew:

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Скачайте Qwen4-35B-A3B. Команда проверит каждый файл и подготовит модель для MacInfer. Потребуется около 120 ГБ свободного места на SSD:

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Начните чат:

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

Запустите `macinfer pull` или `macinfer chat` без аргументов, чтобы выбрать модель интерактивно на вашем Mac. Меню выбора проверяет объём ОЗУ и свободное место на SSD.

## Почему MacInfer

Вы ничего не платите за токены, а ваши запросы никогда не покидают компьютер.

- Большие модели на обычных Mac. MacBook Pro с 24 ГБ ОЗУ запускает DeepSeek-V4-Flash объёмом 156 ГБ со скоростью 7,7 токена в секунду.
- Официальные веса без изменений. MacInfer запускает файлы, опубликованные авторами модели, без преобразования в более компактный числовой формат.
- Данные остаются на вашем Mac. Аккаунт не нужен, локальный сервер принимает подключения только с вашего Mac, а MacInfer не отправляет телеметрию. Сеть используется только при скачивании модели.
- Mac остаётся отзывчивым. Если память нужна другим приложениям, MacInfer возвращает ОЗУ системе macOS.
- Привычные инструменты. Агенты для разработки, такие как Claude Code, Codex, fx, OpenCode, Pi и Zed, могут работать с моделью через локальный сервер.

## Модели

Сейчас MacInfer поддерживает семь семейств открытых моделей. Во время установки каждой модели нужно примерно в два раза больше свободного места на SSD, чем её размер. Первые шесть работают на Mac с 24 ГБ ОЗУ:

- Inkling-2-Mini от Thinking Machines (20 ГБ): компактная и быстрая модель для кодинг-агентов.
- Qwen4-35B-A3B от Qwen (59 ГБ): модель для программирования, которая хорошо стримится с SSD.
- Mistral 5 Nano от Mistral AI (58 ГБ): гибридная модель на 95B параметров, которая стримится с SSD.
- Gemma 4 26B-A4B от Google (51 ГБ): универсальная модель, которая стримится с SSD.
- DeepSeek-V4-Flash от DeepSeek (156 ГБ): модель на 284B параметров, которая стримится с SSD.
- gpt-oss-20b от OpenAI (14 ГБ): полностью помещается в ОЗУ и быстро отвечает на одиночные запросы.
- Mistral 5 Flash от Mistral AI (248 ГБ): лучше всего работает на Mac с 64 ГБ ОЗУ и больше.
- GLM-5.3-Flash от Zhipu AI (320 ГБ): лучше всего работает на Mac со 128 ГБ ОЗУ и больше.

Другие семейства перечислены в [задачах отслеживания](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Точные размеры, форматы весов и скорости смотрите в [руководстве пользователя](docs/usage.md).

## Использование MacInfer с кодинг-агентами

`macinfer serve` запускает локальный сервер на `http://127.0.0.1:8740`. Он поддерживает Anthropic Messages API, а также OpenAI Chat Completions и Responses API.

1. Запустите сервер, указав имя или папку модели:

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   Вы также можете запустить `macinfer serve` без аргументов, чтобы выбрать модель и вывести готовые команды настройки для вашего кодинг-агента. Без `--api-key-file` сервер принимает любой API-ключ, например `macinfer`. Подключиться к нему может только этот Mac.

2. Подключите ваш кодинг-агент. Чтобы запустить Claude Code во втором окне Terminal, выполните:

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. Для другого кодинг-агента возьмите базовый URL и файл конфигурации из таблицы ниже. Перейдите по ссылке, чтобы получить готовый фрагмент конфигурации:

| Кодинг-агент | Статус | Базовый URL | Конфигурация |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Проверено | `http://127.0.0.1:8740` | Переменные оболочки (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Проверено | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Проверено | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Проверено | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Проверено | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Проверено | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Документировано | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Документировано | `http://127.0.0.1:8740` | `settings.json` для Zed |

В [docs/coding-agents.md](docs/coding-agents.md) собраны готовые файлы конфигурации, а в [руководстве пользователя](docs/usage.md#local-api-server) описаны API-ключи и прямые примеры с `curl`.

## Участие в разработке

MacInfer распространяется с открытым исходным кодом, и мы рады любой помощи. Хорошие точки для старта:

- Портирование нового семейства моделей. Каждая [задача отслеживания](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) разбивает работу на этапы, посильные одному человеку.
- Запуск `macinfer bench` на вашем Mac и публикация результата в [обсуждении бенчмарков](https://github.com/macinfer/macinfer/discussions/14).
- Проверка MacInfer с вашим кодинг-агентом и отчёт о том, что работает, а что нет.

Перед открытием pull request прочитайте [CONTRIBUTING.md](CONTRIBUTING.md). Если вы пользуетесь инструментами ИИ, также прочитайте [политику использования ИИ](AI_POLICY.md).

Если MacInfer полезен для вас, вы можете поддержать его разработку на [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe).

## Подробнее

- На [странице проекта](https://macinfer.github.io/macinfer/?lang=ru) есть краткий обзор и калькулятор подбора модели для вашего Mac.
- В [руководстве пользователя](docs/usage.md) описаны все команды, сервер, работа с памятью и сборка из исходного кода.
- В [документе архитектуры](docs/design.md) и [записях решений (ADR)](docs/adr/) объясняется устройство движка.
- В [SECURITY.md](SECURITY.md) описано, как сообщить об уязвимости, а в [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) приведены правила сообщества.
- MacInfer распространяется под лицензией [Apache License 2.0](LICENSE). В [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) перечислены сторонний код, тестовые данные и зависимости сборки.
