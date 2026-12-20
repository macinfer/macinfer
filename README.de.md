<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Aktuelle Version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 Lizenz"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 oder neuer">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Unterstützen"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · Deutsch · <a href="README.ru.md">Русский</a>
</p>

MacInfer führt große offene Sprachmodelle lokal auf deinem Mac aus. Du brauchst weder einen Cloud-Dienst noch ein Konto, und deine Prompts bleiben auf deinem Computer.

MacInfer ist für Mixture-of-Experts-Modelle gebaut. Ein solches Modell teilt sein Wissen in viele kleine Teile auf, die Experts genannt werden. Für jedes Token (ein Wort oder einen Wortteil) nutzt es nur wenige Experts. MacInfer hält die am häufigsten genutzten Experts im RAM. Braucht das Modell einen anderen Expert, liest MacInfer ihn von der SSD. So kann dein Mac ein Modell ausführen, das deutlich größer ist als sein Arbeitsspeicher.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B erklärt Mixture-of-Experts-Modelle und schreibt anschließend seinen NumPy-Code in PyTorch um. Das Modell läuft in Echtzeit auf einem Mac mit M5 Pro und 24 GB RAM. Die erste Antwort startet mit leerem Expert-Cache bei 10 Tokens pro Sekunde, die zweite erreicht 17.

## Erste Schritte

Du brauchst einen Mac mit Apple silicon, M2 oder neuer, und macOS 27.2 oder neuer.

1. Installiere MacInfer mit Homebrew:

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Lade Qwen4-35B-A3B herunter. Der Befehl prüft jede Datei und bereitet das Modell für MacInfer vor. Du brauchst etwa 120 GB freien SSD-Speicher:

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Starte einen Chat:

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

Führe `macinfer pull` oder `macinfer chat` ohne Argumente aus, um ein Modell interaktiv auf deinem Mac auszuwählen. Die Auswahl prüft deinen RAM und freien SSD-Speicher.

## Warum MacInfer

Du zahlst nichts pro Token, und deine Prompts verlassen deinen Computer nie.

- Große Modelle auf normalen Macs. Ein MacBook Pro mit 24 GB RAM führt DeepSeek-V4-Flash, ein 156-GB-Modell, mit 7,7 Tokens pro Sekunde aus.
- Offizielle Gewichte unverändert. MacInfer führt die Dateien aus, die die Modellhersteller veröffentlichen, ohne Umwandlung in ein kleineres Zahlenformat.
- Deine Daten bleiben auf deinem Mac. Kein Konto nötig, der lokale Server akzeptiert nur Verbindungen von deinem Mac und MacInfer sendet keine Telemetrie. Nur der Modelldownload nutzt das Netzwerk.
- Ein Mac, der nutzbar bleibt. Wenn andere Apps Speicher brauchen, gibt MacInfer RAM an macOS zurück.
- Deine eigenen Werkzeuge. Coding-Agenten wie Claude Code, Codex, fx, OpenCode, Pi und Zed können das Modell über den lokalen Server nutzen.

## Modelle

MacInfer unterstützt heute sieben offene Modellfamilien. Jedes Modell braucht bei der Einrichtung etwa das Doppelte seiner Größe an freiem SSD-Speicher. Die ersten sechs laufen auf einem 24-GB-Mac:

- Inkling-2-Mini von Thinking Machines (20 GB) ist klein und schnell für Coding-Agenten.
- Qwen4-35B-A3B von Qwen (59 GB) ist ein Coding-Modell, das gut von der SSD streamt.
- Mistral 5 Nano von Mistral AI (58 GB) ist ein 95B-Hybridmodell, das von der SSD streamt.
- Gemma 4 26B-A4B von Google (51 GB) ist ein allgemeines Modell, das von der SSD streamt.
- DeepSeek-V4-Flash von DeepSeek (156 GB) ist ein 284B-Modell, das von der SSD streamt.
- gpt-oss-20b von OpenAI (14 GB) passt in den RAM und beantwortet einzelne Prompts schnell.
- Mistral 5 Flash von Mistral AI (248 GB) läuft am besten auf Macs mit 64 GB RAM oder mehr.
- GLM-5.3-Flash von Zhipu AI (320 GB) läuft am besten auf Macs mit 128 GB RAM oder mehr.

Weitere Familien haben [Tracking-Issues](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Lies das [Benutzerhandbuch](docs/usage.md) für genaue Größen, Gewichtsformate und Geschwindigkeiten.

## MacInfer mit Coding-Agenten nutzen

`macinfer serve` startet einen lokalen Server auf `http://127.0.0.1:8740`. Er unterstützt die Anthropic Messages API sowie die OpenAI Chat Completions und Responses APIs.

1. Starte den Server mit einem Modellnamen oder Ordner:

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   Du kannst `macinfer serve` auch ohne Argumente starten, um ein Modell auszuwählen und fertige Konfigurationsbefehle für deinen Coding-Agenten auszugeben. Ohne `--api-key-file` akzeptiert der Server jeden API-Schlüssel, zum Beispiel `macinfer`. Nur dieser Mac kann sich verbinden.

2. Verbinde deinen Coding-Agenten. Um Claude Code in einem zweiten Terminal-Fenster zu starten, führe aus:

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. Nutze für einen anderen Coding-Agenten die Basis-URL und die Konfigurationsdatei aus der Tabelle unten. Folge jedem Link für das vollständige Konfigurationsbeispiel:

| Coding-Agent | Status | Basis-URL | Konfiguration |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Getestet | `http://127.0.0.1:8740` | Shell-Variablen (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Getestet | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Getestet | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Getestet | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Getestet | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Getestet | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Dokumentiert | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Dokumentiert | `http://127.0.0.1:8740` | Zed `settings.json` |

Lies [docs/coding-agents.md](docs/coding-agents.md) für Konfigurationsdateien zum Kopieren und das [Benutzerhandbuch](docs/usage.md#local-api-server) für API-Schlüssel und direkte `curl`-Beispiele.

## Mitwirken

MacInfer ist Open Source, und Hilfe ist willkommen. Gute Einstiegspunkte:

- Eine neue Modellfamilie portieren. Jedes [Tracking-Issue](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) teilt die Portierung in Schritte auf, die eine Person allein erledigen kann.
- `macinfer bench` auf deinem Mac ausführen und das Ergebnis in der [Benchmark-Diskussion](https://github.com/macinfer/macinfer/discussions/14) posten.
- MacInfer mit deinem Coding-Agenten testen und melden, was klappt und was nicht.

Lies [CONTRIBUTING.md](CONTRIBUTING.md), bevor du einen Pull Request öffnest. Wenn du KI-Werkzeuge nutzt, lies auch die [Richtlinie zur KI-Nutzung](AI_POLICY.md).

Wenn dir MacInfer hilft, kannst du die Entwicklung über [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe) unterstützen.

## Mehr erfahren

- Die [Projektseite](https://macinfer.github.io/macinfer/?lang=de) bietet einen Überblick und einen Rechner, der Modelle für deinen Mac abschätzt.
- Das [Benutzerhandbuch](docs/usage.md) erklärt alle Befehle, den Server, die Speichernutzung und den Build aus dem Quellcode.
- Das [Designdokument](docs/design.md) und die [Architekturentscheidungen (ADR)](docs/adr/) erklären, wie die Engine arbeitet.
- [SECURITY.md](SECURITY.md) beschreibt, wie du ein Sicherheitsproblem meldest, und [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) nennt die Community-Regeln.
- MacInfer nutzt die [Apache License 2.0](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) listet Upstream-Code, Testdaten und Build-Abhängigkeiten auf.
