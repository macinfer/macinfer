<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Ultima release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Licenza Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 o successivo">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Sponsor"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · Italiano · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer esegue grandi modelli linguistici open sul tuo Mac. Non richiede servizi cloud né account, e i tuoi prompt restano sul tuo computer.

MacInfer è progettato per i modelli mixture-of-experts. Questi modelli dividono la propria conoscenza in molte piccole parti, chiamate expert. Per ogni token (una parola o parte di una parola), il modello usa solo pochi expert. MacInfer mantiene in RAM gli expert usati più spesso. Se il modello ha bisogno di un altro expert, MacInfer lo legge dall'SSD. Così il tuo Mac può eseguire un modello molto più grande della sua memoria.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B spiega i modelli mixture-of-experts, poi riscrive il proprio codice NumPy in PyTorch. Gira in tempo reale su un Mac con M5 Pro e 24 GB di RAM. La prima risposta parte con la cache degli expert vuota a 10 token al secondo, e la seconda raggiunge i 17.

## Per iniziare

Ti serve un Mac con Apple silicon, M2 o successivo, e macOS 27.2 o successivo.

1. Installa MacInfer con Homebrew:

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Scarica Qwen4-35B-A3B. Il comando verifica ogni file e prepara il modello per MacInfer. Servono circa 120 GB di spazio libero su SSD:

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Avvia una chat:

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

Esegui `macinfer pull` o `macinfer chat` senza argomenti per scegliere un modello in modo interattivo sul tuo Mac. Il selettore controlla la RAM e lo spazio libero su SSD.

## Perché MacInfer

Non paghi nulla per token e i tuoi prompt non lasciano mai il tuo computer.

- Modelli grandi su Mac normali. Un MacBook Pro con 24 GB di RAM esegue DeepSeek-V4-Flash, un modello da 156 GB, a 7,7 token al secondo.
- Pesi ufficiali invariati. MacInfer esegue i file pubblicati dagli autori del modello, senza convertirli in un formato numerico più piccolo.
- I tuoi dati restano sul tuo Mac. Non serve alcun account, il server locale accetta connessioni solo dal tuo Mac e MacInfer non invia alcuna telemetria. Solo il download del modello usa la rete.
- Un Mac che resta utilizzabile. Se altre app hanno bisogno di memoria, MacInfer restituisce RAM a macOS.
- I tuoi strumenti abituali. Agenti di coding come Claude Code, Codex, fx, OpenCode, Pi e Zed possono usare il modello tramite il server locale.

## Modelli

Oggi MacInfer esegue sette famiglie di modelli open. Durante la preparazione, ogni modello richiede circa il doppio della propria dimensione in spazio libero su SSD. I primi sei girano su un Mac da 24 GB:

- Inkling-2-Mini di Thinking Machines (20 GB) è piccolo e veloce per gli agenti di coding.
- Qwen4-35B-A3B di Qwen (59 GB) è un modello per il coding che scorre bene in streaming dall'SSD.
- Mistral 5 Nano di Mistral AI (58 GB) è un modello ibrido da 95B che gira in streaming dall'SSD.
- Gemma 4 26B-A4B di Google (51 GB) è un modello generalista che gira in streaming dall'SSD.
- DeepSeek-V4-Flash di DeepSeek (156 GB) è un modello da 284B che gira in streaming dall'SSD.
- gpt-oss-20b di OpenAI (14 GB) entra interamente in RAM e risponde velocemente ai prompt singoli.
- Mistral 5 Flash di Mistral AI (248 GB) dà il meglio su Mac con 64 GB o più di RAM.
- GLM-5.3-Flash di Zhipu AI (320 GB) dà il meglio su Mac con 128 GB o più di RAM.

Altre famiglie hanno delle [issue di tracciamento](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Leggi la [guida utente](docs/usage.md) per dimensioni esatte, formati dei pesi e velocità.

## Usare MacInfer con gli agenti di coding

`macinfer serve` avvia un server locale su `http://127.0.0.1:8740`. Parla l'Anthropic Messages API e le API OpenAI Chat Completions e Responses.

1. Avvia il server con il nome o la cartella di un modello:

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   Puoi anche eseguire `macinfer serve` senza argomenti per scegliere un modello e stampare i comandi di configurazione pronti da copiare per il tuo agente di coding. Senza `--api-key-file`, il server accetta qualsiasi chiave API, ad esempio `macinfer`. Solo questo Mac può collegarsi.

2. Collega il tuo agente di coding. Per avviare Claude Code in una seconda finestra di Terminale, esegui:

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. Per un altro agente di coding, usa il suo URL base e il file di configurazione nella tabella sotto. Segui ogni link per lo snippet di configurazione completo:

| Agente di coding | Stato | URL base | Configurazione |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Testato | `http://127.0.0.1:8740` | Variabili shell (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Testato | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Testato | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Testato | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Testato | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Testato | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Documentato | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Documentato | `http://127.0.0.1:8740` | `settings.json` di Zed |

Leggi [docs/coding-agents.md](docs/coding-agents.md) per i file di configurazione pronti da copiare, e la [guida utente](docs/usage.md#local-api-server) per le chiavi API e gli esempi diretti con `curl`.

## Contribuire

MacInfer è open source e ogni aiuto è benvenuto. Ecco dei buoni punti di partenza:

- Porta una nuova famiglia di modelli. Ogni [issue di tracciamento](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) divide il porting in fasi che una singola persona può completare.
- Esegui `macinfer bench` sul tuo Mac e pubblica il risultato nella [discussione sui benchmark](https://github.com/macinfer/macinfer/discussions/14).
- Prova MacInfer con il tuo agente di coding e segnala cosa funziona e cosa no.

Leggi [CONTRIBUTING.md](CONTRIBUTING.md) prima di aprire una pull request. Se usi strumenti di IA, leggi anche la [politica sull'uso dell'IA](AI_POLICY.md).

Se MacInfer ti è utile, puoi sostenerne lo sviluppo su [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe).

## Approfondisci

- La [pagina del progetto](https://macinfer.github.io/macinfer/?lang=it) offre una panoramica e un calcolatore per dimensionare un modello sul tuo Mac.
- La [guida utente](docs/usage.md) spiega tutti i comandi, il server, l'uso della memoria e la compilazione da sorgente.
- Il [documento di design](docs/design.md) e gli [ADR (decision records)](docs/adr/) spiegano come funziona il motore.
- [SECURITY.md](SECURITY.md) spiega come segnalare un problema di sicurezza, e [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) elenca le regole della community.
- MacInfer utilizza la licenza [Apache License 2.0](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) elenca il codice upstream, i dati di test e le dipendenze di build.
