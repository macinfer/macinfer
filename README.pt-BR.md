<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Versão mais recente"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Licença Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 ou posterior">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Patrocinar"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · Português (Brasil) · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

O MacInfer executa grandes modelos de linguagem abertos no seu Mac. Não exige serviço na nuvem nem conta, e seus prompts permanecem no seu computador.

O MacInfer foi feito para modelos mixture-of-experts. Esse tipo de modelo divide seu conhecimento em muitas partes pequenas, chamadas experts. Para cada token (uma palavra ou parte de uma palavra), o modelo usa apenas alguns experts. O MacInfer mantém na RAM os experts mais usados. Se o modelo precisar de outro expert, o MacInfer o lê do SSD. Assim, seu Mac consegue executar um modelo muito maior que a sua memória.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

O Qwen4-35B-A3B explica modelos mixture-of-experts e depois reescreve seu código NumPy em PyTorch. Ele roda em tempo real em um Mac com M5 Pro e 24 GB de RAM. A primeira resposta começa com o cache de experts vazio a 10 tokens por segundo, e a segunda chega a 17.

## Primeiros passos

Você precisa de um Mac com Apple silicon, M2 ou posterior, e macOS 27.2 ou posterior.

1. Instale o MacInfer com o Homebrew:

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Baixe o Qwen4-35B-A3B. O comando verifica cada arquivo e prepara o modelo para o MacInfer. Você precisa de cerca de 120 GB de espaço livre no SSD:

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Inicie um chat:

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

Execute `macinfer pull` ou `macinfer chat` sem argumentos para escolher um modelo interativamente no seu Mac. O seletor verifica a RAM e o espaço livre no SSD.

## Por que MacInfer

Você não paga nada por token, e seus prompts nunca saem do seu computador.

- Modelos grandes em Macs comuns. Um MacBook Pro com 24 GB de RAM executa o DeepSeek-V4-Flash, um modelo de 156 GB, a 7,7 tokens por segundo.
- Pesos oficiais intactos. O MacInfer executa os arquivos publicados pelos criadores do modelo, sem converter para um formato numérico menor.
- Seus dados ficam no seu Mac. Não é preciso conta, o servidor local aceita conexões apenas do seu Mac e o MacInfer não envia telemetria. Apenas o download do modelo usa a rede.
- Um Mac que continua utilizável. Se outros apps precisarem de memória, o MacInfer devolve RAM para o macOS.
- Suas próprias ferramentas. Agentes de código como Claude Code, Codex, fx, OpenCode, Pi e Zed podem usar o modelo pelo servidor local.

## Modelos

O MacInfer executa sete famílias de modelos abertos hoje. Cada modelo precisa de cerca do dobro do seu tamanho em espaço livre no SSD durante a preparação. Os seis primeiros rodam em um Mac de 24 GB:

- Inkling-2-Mini da Thinking Machines (20 GB) é pequeno e rápido para agentes de código.
- Qwen4-35B-A3B da Qwen (59 GB) é um modelo de código que funciona muito bem com streaming pelo SSD.
- Mistral 5 Nano da Mistral AI (58 GB) é um modelo híbrido de 95B que roda em streaming pelo SSD.
- Gemma 4 26B-A4B do Google (51 GB) é um modelo geral que roda em streaming pelo SSD.
- DeepSeek-V4-Flash da DeepSeek (156 GB) é um modelo de 284B que roda em streaming pelo SSD.
- gpt-oss-20b da OpenAI (14 GB) cabe na RAM e responde rápido a prompts individuais.
- Mistral 5 Flash da Mistral AI (248 GB) roda melhor em Macs com 64 GB ou mais de RAM.
- GLM-5.3-Flash da Zhipu AI (320 GB) roda melhor em Macs com 128 GB ou mais de RAM.

Outras famílias têm [issues de acompanhamento](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Leia o [guia do usuário](docs/usage.md) para tamanhos exatos, formatos de pesos e velocidades.

## Usar o MacInfer com agentes de código

`macinfer serve` inicia um servidor local em `http://127.0.0.1:8740`. Ele fala a Anthropic Messages API e as APIs OpenAI Chat Completions e Responses.

1. Inicie o servidor com o nome ou a pasta de um modelo:

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   Você também pode executar `macinfer serve` sem argumentos para escolher um modelo e imprimir comandos de configuração prontos para copiar para seu agente de código. Sem `--api-key-file`, o servidor aceita qualquer chave de API, como `macinfer`. Somente este Mac pode se conectar a ele.

2. Conecte seu agente de código. Para iniciar o Claude Code em uma segunda janela do Terminal, execute:

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. Para outro agente de código, use a URL base e o arquivo de configuração da tabela abaixo. Siga cada link para ver o trecho de configuração completo:

| Agente de código | Status | URL base | Configuração |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Testado | `http://127.0.0.1:8740` | Variáveis de shell (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Testado | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Testado | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Testado | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Testado | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Testado | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Documentado | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Documentado | `http://127.0.0.1:8740` | `settings.json` do Zed |

Leia [docs/coding-agents.md](docs/coding-agents.md) para arquivos de configuração prontos para copiar e o [guia do usuário](docs/usage.md#local-api-server) para chaves de API e exemplos diretos com `curl`.

## Contribuir

O MacInfer é de código aberto e toda ajuda é bem-vinda. Bons lugares para começar:

- Portar uma nova família de modelos. Cada [issue de acompanhamento](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) divide o porte em etapas que uma pessoa consegue concluir.
- Executar `macinfer bench` no seu Mac e publicar o resultado na [discussão de benchmarks](https://github.com/macinfer/macinfer/discussions/14).
- Testar o MacInfer com seu agente de código e relatar o que funciona e o que não funciona.

Leia [CONTRIBUTING.md](CONTRIBUTING.md) antes de abrir um pull request. Se você usar ferramentas de IA, leia também a [política de uso de IA](AI_POLICY.md).

Se o MacInfer for útil para você, é possível apoiar o desenvolvimento no [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe).

## Saiba mais

- A [página do projeto](https://macinfer.github.io/macinfer/?lang=pt-BR) tem uma visão geral e uma calculadora para dimensionar um modelo para o seu Mac.
- O [guia do usuário](docs/usage.md) explica todos os comandos, o servidor, o uso de memória e a compilação a partir do código-fonte.
- O [documento de design](docs/design.md) e os [registros de decisão (ADRs)](docs/adr/) explicam como o motor funciona.
- [SECURITY.md](SECURITY.md) mostra como relatar um problema de segurança, e [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) lista as regras da comunidade.
- O MacInfer usa a [Apache License 2.0](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lista o código upstream, os dados de teste e as dependências de compilação.
