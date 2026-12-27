"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["pt-BR"] = {
  metaDescription:
    "Execute modelos mixture-of-experts de ponta no seu Mac. Mantenha os experts mais usados na RAM, carregue o resto em streaming do SSD NVMe e sirva as APIs da Anthropic e da OpenAI localmente.",
  strings: {
    "nav.homeLabel": "Início do MacInfer",
    "nav.primaryLabel": "Navegação principal",
    "nav.mobileLabel": "Navegação móvel",
    "nav.langLabel": "Idioma",
    "nav.quickstart": "Início rápido",
    "nav.apis": "APIs",
    "nav.calculator": "Calculadora",
    "nav.benchmarks": "Benchmarks",
    "nav.models": "Modelos",
    "nav.docs": "Documentação",
    "nav.github": "GitHub",
    "nav.menu": "Menu",
    "nav.close": "Fechar",
    "ui.copy": "Copiar",
    "ui.copied": "Copiado",
    "hero.title": "Execute modelos MoE de ponta no seu Mac",
    "hero.lead":
      "Mantenha os experts mais usados na RAM unificada, carregue o restante em streaming do SSD NVMe e rode checkpoints oficiais intactos. Sem API na nuvem, sem requantização e com um cache de experts que devolve RAM quando outros apps precisam.",
    "hero.ctaStart": "Começar agora",
    "hero.ctaSize": "Dimensionar seu Mac",
    "hero.proof1Val": "284B em 24 GB de RAM",
    "hero.proof1Desc": "DeepSeek-V4-Flash (156 GB) a 7,7 tok/s exato, 10,0 tok/s com roteamento sensível ao cache",
    "hero.proof2Val": "Zero requantização",
    "hero.proof2Desc": "Checkpoints oficiais de 4 e 8 bits verificados byte a byte",
    "hero.proof3Val": "APIs Anthropic e OpenAI",
    "hero.tabChat": "Chat no terminal",
    "hero.tabServe": "Servidor de API local",
    "hero.tabRepack": "Preparar modelo",
    "qs.title": "Início rápido",
    "server.title": "APIs locais para agentes de código e aplicativos",
    "server.colApi": "API",
    "server.colRoute": "Rota",
    "server.colUsedBy": "Usado por",
    "server.usedOpenai": "fx, apps feitos com o OpenAI SDK",
    "server.codeTitle": "Sirva o Qwen4-35B-A3B e envie uma requisição",
    "why.title": "Por que MacInfer",
    "why.lead": "O MacInfer executa grandes modelos abertos no seu Mac. Você não paga nada por token e seus prompts nunca saem do seu computador.",
    "why.colCap": "Capacidade",
    "why.colEngine": "MacInfer",
    "why.r1Title": "Modelos MoE maiores que a RAM",
    "why.r1Desc": "Faz streaming de experts frios do SSD NVMe com pré-busca antecipada. O DeepSeek-V4-Flash (156 GB) decodifica a 7,7 tok/s em 24 GB.",
    "why.r2Title": "Pesos oficiais dos checkpoints",
    "why.r2Desc": "Executa MXFP4, NVFP4, MXFP8, FP8 e BF16 sem alterações. O repack nunca muda um único valor.",
    "why.r3Title": "Seus dados ficam no seu Mac",
    "why.r3Desc": "Sem conta e sem telemetria. O servidor local aceita conexões apenas deste Mac, e somente o download do modelo usa a rede.",
    "why.r4Title": "Mac responsivo sob pressão de memória",
    "why.r4Desc": "O monitor de memória devolve blocos de cache de 512 MiB a 1,4 GB ao macOS",
    "why.r5Title": "Integração com fluxos de agentes",
    "why.r5Desc": "APIs locais Anthropic e OpenAI com reuso de prompt em RAM + SSD",
    "calc.title": "Calculadora de dimensionamento",
    "calc.lead": "Escolha chip, memória unificada e modelo para estimar o cache automático de experts e o comando recomendado",
    "calc.chip": "Chip",
    "calc.ram": "RAM unificada",
    "calc.model": "Modelo",
    "calc.legendFixed": "Fixos + estado:",
    "calc.legendCache": "Cache de experts:",
    "calc.legendOs": "macOS + margem:",
    "calc.kvExperts": "Experts na RAM",
    "calc.kvBw": "Largura de banda",
    "calc.kvDisk": "Repack no SSD",
    "calc.kvCommands": "Comandos",
    "calc.verdictLow": "Os pesos fixos ({fixed} GB) deixam pouca RAM para experts em {ram} GB",
    "calc.verdictFull": "Todos os experts cabem na RAM unificada de {ram} GB. Zero leituras de SSD após o aquecimento.",
    "calc.verdictGptOss16": "Passe --cache-gb 4 em Macs de 16 GB para deixar RAM para o macOS e outros apps enquanto experts frios vêm do SSD",
    "calc.verdictStream": "Cerca de {pct}% dos experts ficam quentes na RAM enquanto os frios vêm em streaming do SSD",
    "bench.title": "Benchmarks",
    "bench.tabModels": "Modelos",
    "bench.tabStreaming": "Streaming e monitor de memória",
    "models.title": "Modelos suportados",
    "models.lead": "Sete famílias MoE de pesos abertos rodando checkpoints oficiais com geração de texto",
    "models.colModel": "Modelo",
    "models.colParams": "Parâmetros",
    "models.colFormats": "Formatos",
    "models.colRepack": "Repack",
    "models.colDecode": "Decode (M5 Pro 24 GB)",
    "models.colPrefill": "Prefill",
    "models.gptDecode": "65 a 67 tok/s",
    "models.gptDecodeSub": "na RAM",
    "models.gptPrefill": "2.179 a 2.804 tok/s",
    "models.gptPrefillSub": "prompts de 1K a 8K",
    "models.inkDecode": "24,8 a 25,0 tok/s",
    "models.inkDecodeSub": "cache de 6 GB",
    "models.inkPrefillSub": "2,1 s / 1K tokens",
    "models.qwenDecode": "30,5 a 32,0 tok/s",
    "models.qwenDecodeSub": "cache 10 GB · 25,2 em 6 GB com bônus",
    "models.qwenPrefillSub": "4,6 s / 2,4K tokens",
    "models.dsDecodeSub": "10,0 com bônus de cache",
    "models.dsPrefillSub": "10,4 s / 2K tokens",
    "models.gemmaDecode": "9,2 a 13,4 tok/s",
    "models.gemmaDecodeSub": "ctx 2,3K / código",
    "models.gemmaPrefill": "28 a 31 tok/s",
    "models.gemmaPrefillSub": "3,3 a 5,9 s / turno",
    "models.m5DecodeSub": "cache de 8,3 GB · 20,5 com bônus de cache",
    "models.m5PrefillSub": "7,3 s / 1K tokens",
    "footer.license": "MacInfer · Licença Apache 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "Design",
    "footer.contributing": "Contribuir",
    "footer.security": "Segurança",
    "footer.notices": "Avisos"
  },
  html: {
    "hero.proof3DescHtml": "Backend local <code>127.0.0.1:8740</code> para agentes de código e SDKs",
    "qs.footnoteHtml":
      'Ou execute <code>macinfer pull</code>, <code>macinfer chat</code> ou <code>macinfer serve</code> sem argumentos para escolher um modelo interativamente. Prefere compilar a partir do código-fonte? Siga as instruções de CMake no <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.pt-BR.md" data-repo-path="blob/main/README.pt-BR.md" data-readme-link="true" target="_blank" rel="noopener">README</a>.',
    "server.leadHtml":
      "<code>macinfer serve</code> inicia um servidor em <code>127.0.0.1:8740</code> acessível apenas por este Mac. Ele suporta três APIs:",
    "bench.leadHtml":
      "Builds de release em um Apple M5 Pro com 24 GB de RAM (307 GB/s nominal, 287,8 GB/s medido), macOS 27.2.1 e Xcode 27.3. Barras escuras mostram o MacInfer atual. Barras cinzas mostram uma versão anterior. Os scripts reproduzíveis ficam em <code>bench/</code>."
  },
  quickstart: {
    step1: {
      title: "1. Instale o MacInfer",
      desc: "Instale macinfer e macinfer-repack com o Homebrew"
    },
    models: {
      inkling: [
        {
          title: "2. Baixe o Inkling-2-Mini (20 GB)",
          desc: "pull baixa o checkpoint oficial do Hugging Face, compara todos os checksums e reempacota os experts em ~/.macinfer/models"
        },
        {
          title: "3. Inicie um chat",
          desc: "Mantenha o estado da conversa entre turnos no terminal"
        }
      ],
      mistral5: [
        {
          title: "2. Baixe o Mistral 5 Nano (63,3 GB)",
          desc: "pull baixa o checkpoint oficial MXFP4 e BF16 do Hugging Face, descarta os pesos de visão e MTP e reempacota 57,9 GB de pesos de texto."
        },
        {
          title: "3. Inicie um chat",
          desc: "Usa tokenização Tekken v15, dimensionamento automático de cache e monitor dinâmico de memória. Passe --effort off para respostas sem raciocínio."
        }
      ],
      gemma4: [
        {
          title: "2. Baixe o Gemma 4 26B-A4B (51,6 GB)",
          desc: "pull baixa o checkpoint BF16 oficial do Hugging Face, verifica cada arquivo, descarta a torre de visão e reempacota 50,5 GB de pesos de texto."
        },
        {
          title: "3. Inicie um chat",
          desc: "Usa atenção split-KV, dimensionamento automático de cache e monitor dinâmico de memória. Passe --effort high para o modo de raciocínio."
        }
      ],
      gptoss: [
        {
          title: "2. Baixe o gpt-oss-20b (14 GB)",
          desc: "pull baixa apenas os arquivos MXFP4 e BF16 lidos pelo MacInfer (13,8 de 41,3 GB), verifica os checksums e faz o repack"
        },
        {
          title: "3. Gere texto",
          desc: "Roda na GPU por padrão. Adicione --cache-gb 4 em Macs de 16 GB ou --cpu para cálculo na CPU."
        }
      ],
      qwen: [
        {
          title: "2. Baixe o Qwen4-35B-A3B-FP8 (60 GB)",
          desc: "pull baixa a versão FP8 oficial do Hugging Face, verifica todos os checksums e faz o repack. O repack ocupa 58,5 GB no SSD. O MacInfer recusa a versão BF16 porque nunca quantiza pesos."
        },
        {
          title: "3. Inicie um chat",
          desc: "Usa cache automático e monitor de memória. Passe --cache-bonus 0.32 para reduzir leituras do SSD em caches menores, ou --effort off para respostas sem raciocínio."
        }
      ],
      deepseek: [
        {
          title: "2. Baixe o DeepSeek-V4-Flash-0731 (167 GB)",
          desc: "pull verifica antes se o SSD tem espaço para o download e o repack de 156 GB. Se o download parar, execute o comando novamente para continuar de onde parou."
        },
        {
          title: "3. Inicie um chat",
          desc: "Usa cache automático, monitor de memória e --cache-bonus 0.32 (passe 0 para roteamento exato)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "Velocidade de decode",
          sub: "Tokens por segundo enquanto o modelo escreve a resposta",
          bars: [
            "gpt-oss-20b (todos os experts na RAM)",
            "Inkling-2-Mini (cache fixo de 6 GB)",
            "Inkling-2-Mini (cache de 8 GB, contexto 31,2K)",
            "Qwen4-35B-A3B (cache de 10 GB)",
            "Qwen4-35B-A3B (cache de 6 GB, bônus de cache 0,32, prompt 2,4K)",
            "Qwen4-35B-A3B (cache de 6 GB, roteador exato, prompt 2,4K)",
            "Mistral 5 Nano (cache de 8,3 GB, roteador exato)",
            "Gemma 4 26B-A4B (cache automático, turno de código aquecido)",
            "DeepSeek-V4-Flash (cache de 8 GB, bônus de cache 0,32)",
            "Gemma 4 26B-A4B (cache automático, contexto 2,3K, split-KV)",
            "DeepSeek-V4-Flash (cache de 8 GB, roteador exato)"
          ]
        },
        {
          title: "Velocidade de prompt (prefill)",
          sub: "Tokens por segundo enquanto o modelo lê todo o prompt",
          bars: [
            "gpt-oss-20b (todos os experts na RAM, prompt de 1.024 tokens)",
            "gpt-oss-20b (todos os experts na RAM, prompt de 2.048 tokens)",
            "gpt-oss-20b (todos os experts na RAM, prompt de 8.192 tokens)",
            "Inkling-2-Mini (cache de 8 GB, prompt de 1.024 tokens)",
            "Qwen4-35B-A3B (cache de 6 GB, prompt de 2.423 tokens)",
            "DeepSeek-V4-Flash (cache de 8 GB, prompt de 2.048 tokens)",
            "Mistral 5 Nano (cache de 8,3 GB, prompt de 1.016 tokens)"
          ]
        }
      ],
      footnote: "O gpt-oss-20b cabe na RAM. Os demais modelos carregam experts em streaming do SSD para o cache."
    },
    streaming: {
      groups: [
        {
          title: "Velocidade de decode do DeepSeek-V4-Flash por build",
          sub: "Tokens por segundo no repack oficial de 156 GB, em streaming do SSD com 24 GB de RAM",
          bars: [
            "Roteamento sensível ao cache (bônus 0,32, prompt de código)",
            "Roteador exato (pré-busca, pool único, codificação adiantada)",
            "Kernels paralelos (antes da pré-busca)",
            "Primeira build com streaming em GPU (cache de 8 GB)"
          ]
        },
        {
          title: "Velocidade de decode do Inkling-2-Mini com apps habituais abertos",
          sub: "Mediana de tokens por segundo em 3 rodadas enquanto outros apps pressionam a RAM",
          bars: [
            "Inkling-2-Mini (monitor de memória ativo)",
            "Inkling-2-Mini (monitor de memória desativado)"
          ]
        },
        {
          title: "Qualidade de roteamento do DeepSeek-V4-Flash",
          sub: "Respostas corretas em 100 perguntas do conjunto de qualidade",
          bars: [
            "DeepSeek-V4-Flash (bônus de cache 0,32)",
            "DeepSeek-V4-Flash (roteador exato, KV cache BF16)"
          ]
        }
      ],
      footnote: "Um preditor opcional de 84 MB para o DeepSeek-V4 reduz leituras do SSD em 17 a 20% e acelera o decode em 6,8 a 6,9%."
    }
  }
};
