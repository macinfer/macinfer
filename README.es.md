<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Última versión"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Licencia Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 o posterior">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Patrocinar"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · Español · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer ejecuta grandes modelos de lenguaje abiertos en tu Mac. No necesita servicios en la nube ni cuenta, y tus prompts se quedan en tu equipo.

MacInfer está diseñado para modelos mixture-of-experts. Un modelo de este tipo divide su conocimiento en muchas partes pequeñas llamadas expertos. Para cada token (una palabra o parte de una palabra), usa solo unos pocos expertos. MacInfer mantiene en RAM los expertos que el modelo usa con más frecuencia. Si el modelo necesita otro experto, MacInfer lo lee desde el SSD. Así tu Mac puede ejecutar un modelo mucho mayor que su memoria.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B explica los modelos mixture-of-experts y luego reescribe su código NumPy en PyTorch. Funciona en tiempo real en un Mac con M5 Pro y 24 GB de RAM. La primera respuesta empieza con la caché de expertos vacía a 10 tokens por segundo, y la segunda llega a 17.

## Primeros pasos

Necesitas un Mac con Apple silicon, M2 o posterior, y macOS 27.2 o posterior.

1. Instala MacInfer con Homebrew:

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Descarga Qwen4-35B-A3B. El comando comprueba cada archivo y prepara el modelo para MacInfer. Necesitas unos 120 GB de espacio libre en el SSD:

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Inicia un chat:

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

Ejecuta `macinfer pull` o `macinfer chat` sin argumentos para elegir un modelo de forma interactiva en tu Mac. El selector comprueba tu RAM y el espacio libre en el SSD.

## Por qué MacInfer

No pagas nada por token y tus prompts nunca salen de tu ordenador.

- Modelos grandes en Macs normales. Un MacBook Pro con 24 GB de RAM ejecuta DeepSeek-V4-Flash, un modelo de 156 GB, a 7,7 tokens por segundo.
- Pesos oficiales intactos. MacInfer ejecuta los archivos que publican los creadores del modelo, sin convertirlos a un formato numérico más pequeño.
- Tus datos se quedan en tu Mac. No hace falta cuenta, el servidor local solo acepta conexiones desde tu Mac y MacInfer no envía telemetría. Solo la descarga del modelo usa la red.
- Un Mac que sigue siendo usable. Si otras aplicaciones necesitan memoria, MacInfer devuelve RAM a macOS.
- Tus propias herramientas. Agentes de programación como Claude Code, Codex, fx, OpenCode, Pi y Zed pueden usar el modelo mediante el servidor local.

## Modelos

MacInfer ejecuta hoy siete familias de modelos abiertos. Cada modelo necesita alrededor del doble de su tamaño en espacio libre en el SSD durante la preparación. Los seis primeros funcionan en un Mac de 24 GB:

- Inkling-2-Mini de Thinking Machines (20 GB) es pequeño y rápido para agentes de programación.
- Qwen4-35B-A3B de Qwen (59 GB) es un modelo de programación que funciona muy bien en streaming desde el SSD.
- Mistral 5 Nano de Mistral AI (58 GB) es un modelo híbrido de 95B que funciona en streaming desde el SSD.
- Gemma 4 26B-A4B de Google (51 GB) es un modelo general que funciona en streaming desde el SSD.
- DeepSeek-V4-Flash de DeepSeek (156 GB) es un modelo de 284B que funciona en streaming desde el SSD.
- gpt-oss-20b de OpenAI (14 GB) cabe en la RAM y responde rápido a prompts individuales.
- Mistral 5 Flash de Mistral AI (248 GB) rinde mejor en Macs con 64 GB o más de RAM.
- GLM-5.3-Flash de Zhipu AI (320 GB) rinde mejor en Macs con 128 GB o más de RAM.

Otras familias tienen [issues de seguimiento](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Lee la [guía de usuario](docs/usage.md) para consultar tamaños exactos, formatos de pesos y velocidades.

## Usar MacInfer con agentes de programación

`macinfer serve` inicia un servidor local en `http://127.0.0.1:8740`. Soporta la Anthropic Messages API y las APIs OpenAI Chat Completions y Responses.

1. Inicia el servidor con el nombre o la carpeta de un modelo:

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   También puedes ejecutar `macinfer serve` sin argumentos para elegir un modelo e imprimir comandos de configuración listos para copiar para tu agente de programación. Sin `--api-key-file`, el servidor acepta cualquier clave de API, como `macinfer`. Solo este Mac puede conectarse a él.

2. Conecta tu agente de programación. Para iniciar Claude Code en una segunda ventana de Terminal, ejecuta:

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. Para otro agente de programación, usa su URL base y su archivo de configuración de la tabla siguiente. Sigue cada enlace para ver el bloque de configuración completo:

| Agente de programación | Estado | URL base | Configuración |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Probado | `http://127.0.0.1:8740` | Variables de shell (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Probado | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Probado | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Probado | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Probado | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Probado | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Documentado | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Documentado | `http://127.0.0.1:8740` | `settings.json` de Zed |

Lee [docs/coding-agents.md](docs/coding-agents.md) para ver archivos de configuración listos para copiar y la [guía de usuario](docs/usage.md#local-api-server) para claves de API y ejemplos directos con `curl`.

## Contribuir

MacInfer es código abierto y toda ayuda es bienvenida. Buenos puntos de partida:

- Portar una nueva familia de modelos. Cada [issue de seguimiento](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) divide el port en fases que una sola persona puede completar.
- Ejecutar `macinfer bench` en tu Mac y publicar el resultado en la [discusión de benchmarks](https://github.com/macinfer/macinfer/discussions/14).
- Probar MacInfer con tu agente de programación e informar de lo que funciona y lo que no.

Lee [CONTRIBUTING.md](CONTRIBUTING.md) antes de abrir un pull request. Si usas herramientas de IA, lee también la [política de uso de IA](AI_POLICY.md).

Si MacInfer te resulta útil, puedes apoyar su desarrollo en [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe).

## Más información

- La [página del proyecto](https://macinfer.github.io/macinfer/?lang=es) incluye una vista general y una calculadora para dimensionar un modelo en tu Mac.
- La [guía de usuario](docs/usage.md) explica todos los comandos, el servidor, el uso de memoria y la compilación desde el código fuente.
- El [documento de diseño](docs/design.md) y los [registros de decisión (ADR)](docs/adr/) explican cómo funciona el motor.
- [SECURITY.md](SECURITY.md) indica cómo informar de un problema de seguridad, y [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) recoge las normas de la comunidad.
- MacInfer usa la licencia [Apache License 2.0](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) enumera el código upstream, los datos de prueba y las dependencias de compilación.
