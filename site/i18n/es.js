"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["es"] = {
  metaDescription:
    "Ejecuta modelos mixture-of-experts de frontera en tu Mac. Mantén los expertos más usados en RAM, carga el resto en streaming desde el SSD NVMe y sirve las APIs de Anthropic y OpenAI en local.",
  strings: {
    "nav.homeLabel": "Inicio de MacInfer",
    "nav.primaryLabel": "Navegación principal",
    "nav.mobileLabel": "Navegación móvil",
    "nav.langLabel": "Idioma",
    "nav.quickstart": "Inicio rápido",
    "nav.apis": "APIs",
    "nav.calculator": "Calculadora",
    "nav.benchmarks": "Benchmarks",
    "nav.models": "Modelos",
    "nav.docs": "Documentación",
    "nav.github": "GitHub",
    "nav.menu": "Menú",
    "nav.close": "Cerrar",
    "ui.copy": "Copiar",
    "ui.copied": "Copiado",
    "hero.title": "Ejecuta modelos MoE de frontera en tu Mac",
    "hero.lead":
      "Mantén los expertos más usados en la RAM unificada, carga el resto en streaming desde tu SSD NVMe y ejecuta los checkpoints oficiales sin cambios. Sin API en la nube, sin recuantización y con una caché de expertos que devuelve RAM cuando otras apps la necesitan.",
    "hero.ctaStart": "Empezar",
    "hero.ctaSize": "Dimensiona tu Mac",
    "hero.proof1Val": "284B en 24 GB de RAM",
    "hero.proof1Desc": "DeepSeek-V4-Flash (156 GB) a 7,7 tok/s exactos, 10,0 tok/s con enrutado consciente de caché",
    "hero.proof2Val": "Cero recuantización",
    "hero.proof2Desc": "Checkpoints oficiales de 4 y 8 bits verificados byte a byte",
    "hero.proof3Val": "APIs de Anthropic y OpenAI",
    "hero.tabChat": "Chat en terminal",
    "hero.tabServe": "Servidor API local",
    "hero.tabRepack": "Preparar modelo",
    "qs.title": "Inicio rápido",
    "server.title": "APIs locales para agentes de programación y apps",
    "server.colApi": "API",
    "server.colRoute": "Ruta",
    "server.colUsedBy": "Usada por",
    "server.usedOpenai": "fx, apps basadas en el SDK de OpenAI",
    "server.codeTitle": "Sirve Qwen4-35B-A3B y envía una solicitud",
    "why.title": "Por qué MacInfer",
    "why.lead": "MacInfer ejecuta grandes modelos abiertos en tu Mac. No pagas nada por token y tus prompts nunca salen de tu ordenador.",
    "why.colCap": "Capacidad",
    "why.colEngine": "MacInfer",
    "why.r1Title": "Modelos MoE más grandes que la RAM",
    "why.r1Desc": "Carga expertos fríos en streaming desde el SSD NVMe con precarga anticipada. DeepSeek-V4-Flash (156 GB) decodifica a 7,7 tok/s en 24 GB.",
    "why.r2Title": "Pesos oficiales de checkpoint",
    "why.r2Desc": "Ejecuta MXFP4, NVFP4, MXFP8, FP8 y BF16 intactos. El repack nunca cambia ningún valor.",
    "why.r3Title": "Tus datos se quedan en tu Mac",
    "why.r3Desc": "Sin cuenta ni telemetría. El servidor local solo acepta conexiones desde este Mac, y solo la descarga del modelo usa la red.",
    "why.r4Title": "Mac ágil bajo presión de memoria",
    "why.r4Desc": "El monitor de memoria devuelve bloques de caché de 512 MiB a 1,4 GB a macOS",
    "why.r5Title": "Integración con agentes",
    "why.r5Desc": "APIs locales de Anthropic y OpenAI con reutilización de prompts en RAM + SSD",
    "calc.title": "Calculadora para tu Mac",
    "calc.lead": "Elige un chip, tamaño de RAM unificada y modelo para estimar la caché automática de expertos y el comando recomendado",
    "calc.chip": "Chip",
    "calc.ram": "RAM unificada",
    "calc.model": "Modelo",
    "calc.legendFixed": "Fijos + estado:",
    "calc.legendCache": "Caché de expertos:",
    "calc.legendOs": "macOS + margen:",
    "calc.kvExperts": "Expertos en RAM",
    "calc.kvBw": "Ancho de banda RAM",
    "calc.kvDisk": "Repack en SSD",
    "calc.kvCommands": "Comandos",
    "calc.verdictLow": "Los pesos fijos ({fixed} GB) dejan poca RAM para expertos en {ram} GB",
    "calc.verdictFull": "Todos los expertos caben en la RAM unificada de {ram} GB. Cero lecturas de SSD tras el calentamiento.",
    "calc.verdictGptOss16": "Pasa --cache-gb 4 en Macs de 16 GB para dejar RAM a macOS y otras apps mientras los expertos fríos llegan desde el SSD",
    "calc.verdictStream": "Alrededor del {pct}% de los expertos permanecen en RAM mientras los fríos se leen en streaming desde el SSD",
    "bench.title": "Benchmarks",
    "bench.tabModels": "Modelos",
    "bench.tabStreaming": "Streaming y monitor de memoria",
    "models.title": "Modelos compatibles",
    "models.lead": "Siete familias MoE de pesos abiertos que ejecutan checkpoints oficiales con generación de texto",
    "models.colModel": "Modelo",
    "models.colParams": "Parámetros",
    "models.colFormats": "Formatos",
    "models.colRepack": "Repack",
    "models.colDecode": "Decode (M5 Pro 24 GB)",
    "models.colPrefill": "Prefill",
    "models.gptDecode": "65 a 67 tok/s",
    "models.gptDecodeSub": "en RAM",
    "models.gptPrefill": "2.179 a 2.804 tok/s",
    "models.gptPrefillSub": "prompts de 1K a 8K",
    "models.inkDecode": "24,8 a 25,0 tok/s",
    "models.inkDecodeSub": "caché 6 GB",
    "models.inkPrefillSub": "2,1 s / 1K tokens",
    "models.qwenDecode": "30,5 a 32,0 tok/s",
    "models.qwenDecodeSub": "caché 10 GB · 25,2 en 6 GB con bono",
    "models.qwenPrefillSub": "4,6 s / 2,4K tokens",
    "models.dsDecodeSub": "10,0 con bono de caché",
    "models.dsPrefillSub": "10,4 s / 2K tokens",
    "models.gemmaDecode": "9,2 a 13,4 tok/s",
    "models.gemmaDecodeSub": "ctx 2,3K / programación",
    "models.gemmaPrefill": "28 a 31 tok/s",
    "models.gemmaPrefillSub": "3,3 a 5,9 s / turno",
    "models.m5DecodeSub": "caché 8,3 GB · 20,5 con bono de caché",
    "models.m5PrefillSub": "7,3 s / 1K tokens",
    "footer.license": "MacInfer · Licencia Apache 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "Diseño",
    "footer.contributing": "Contribuir",
    "footer.security": "Seguridad",
    "footer.notices": "Avisos"
  },
  html: {
    "hero.proof3DescHtml": "Backend local <code>127.0.0.1:8740</code> para agentes de programación y SDKs",
    "qs.footnoteHtml":
      'O ejecuta <code>macinfer pull</code>, <code>macinfer chat</code> o <code>macinfer serve</code> sin argumentos para elegir un modelo de forma interactiva. ¿Prefieres compilar desde el código fuente? Sigue las instrucciones de CMake en el <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.es.md" data-repo-path="blob/main/README.es.md" data-readme-link="true" target="_blank" rel="noopener">README</a>.',
    "server.leadHtml":
      "<code>macinfer serve</code> inicia un servidor en <code>127.0.0.1:8740</code> al que solo puede acceder este Mac. Admite tres APIs:",
    "bench.leadHtml":
      "Compilaciones release en un Apple M5 Pro con 24 GB de RAM (307 GB/s nominales, 287,8 GB/s medidos), macOS 27.2.1 y Xcode 27.3. Las barras oscuras muestran MacInfer hoy. Las barras grises muestran una compilación anterior. Los scripts reproducibles están en <code>bench/</code>."
  },
  quickstart: {
    step1: {
      title: "1. Instala MacInfer",
      desc: "Instala macinfer y macinfer-repack con Homebrew"
    },
    models: {
      inkling: [
        {
          title: "2. Descarga Inkling-2-Mini (20 GB)",
          desc: "pull descarga el checkpoint oficial desde Hugging Face, verifica cada suma de comprobación y reempaqueta los expertos en ~/.macinfer/models"
        },
        {
          title: "3. Inicia un chat",
          desc: "Mantén el estado de la conversación entre turnos en la terminal"
        }
      ],
      mistral5: [
        {
          title: "2. Descarga Mistral 5 Nano (63,3 GB)",
          desc: "pull descarga el checkpoint oficial MXFP4 y BF16 desde Hugging Face, descarta los pesos de visión y MTP y reempaqueta 57,9 GB de pesos de texto."
        },
        {
          title: "3. Inicia un chat",
          desc: "Usa tokenización Tekken v15, ajuste automático de caché y monitor dinámico de memoria. Pasa --effort off para respuestas sin razonamiento."
        }
      ],
      gemma4: [
        {
          title: "2. Descarga Gemma 4 26B-A4B (51,6 GB)",
          desc: "pull descarga el checkpoint BF16 oficial desde Hugging Face, comprueba cada archivo, descarta la torre de visión y reempaqueta 50,5 GB de pesos de texto."
        },
        {
          title: "3. Inicia un chat",
          desc: "Usa atención split-KV, ajuste automático de caché y monitor dinámico de memoria. Pasa --effort high para el modo de razonamiento."
        }
      ],
      gptoss: [
        {
          title: "2. Descarga gpt-oss-20b (14 GB)",
          desc: "pull descarga solo los archivos MXFP4 y BF16 que lee MacInfer (13,8 de 41,3 GB), comprueba sus checksums y los reempaqueta"
        },
        {
          title: "3. Genera texto",
          desc: "Se ejecuta en GPU por defecto. Añade --cache-gb 4 en Macs de 16 GB o --cpu para cálculo en CPU."
        }
      ],
      qwen: [
        {
          title: "2. Descarga Qwen4-35B-A3B-FP8 (60 GB)",
          desc: "pull descarga la versión FP8 oficial desde Hugging Face, verifica todos los checksums y la reempaqueta. El repack ocupa 58,5 GB en SSD. MacInfer rechaza la versión BF16 porque nunca cuantiza pesos."
        },
        {
          title: "3. Inicia un chat",
          desc: "Usa ajuste automático de caché y monitor de memoria. Pasa --cache-bonus 0.32 para reducir lecturas SSD en cachés pequeñas, o --effort off para respuestas sin razonamiento."
        }
      ],
      deepseek: [
        {
          title: "2. Descarga DeepSeek-V4-Flash-0731 (167 GB)",
          desc: "pull comprueba primero que el SSD tenga espacio para la descarga y el repack de 156 GB. Si se detiene, vuelve a ejecutar el comando para reanudarla."
        },
        {
          title: "3. Inicia un chat",
          desc: "Usa ajuste automático de caché, monitor de memoria y --cache-bonus 0.32 (pasa 0 para enrutado exacto)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "Velocidad de decode",
          sub: "Tokens por segundo mientras el modelo escribe su respuesta",
          bars: [
            "gpt-oss-20b (todos los expertos en RAM)",
            "Inkling-2-Mini (caché fija de 6 GB)",
            "Inkling-2-Mini (caché de 8 GB, contexto 31,2K)",
            "Qwen4-35B-A3B (caché de 10 GB)",
            "Qwen4-35B-A3B (caché de 6 GB, bono de caché 0,32, prompt 2,4K)",
            "Qwen4-35B-A3B (caché de 6 GB, router exacto, prompt 2,4K)",
            "Mistral 5 Nano (caché de 8,3 GB, router exacto)",
            "Gemma 4 26B-A4B (caché automática, turno de código caliente)",
            "DeepSeek-V4-Flash (caché de 8 GB, bono de caché 0,32)",
            "Gemma 4 26B-A4B (caché automática, contexto 2,3K, split-KV)",
            "DeepSeek-V4-Flash (caché de 8 GB, router exacto)"
          ]
        },
        {
          title: "Velocidad de prompt (prefill)",
          sub: "Tokens por segundo mientras el modelo lee todo el prompt",
          bars: [
            "gpt-oss-20b (todos los expertos en RAM, prompt de 1.024 tokens)",
            "gpt-oss-20b (todos los expertos en RAM, prompt de 2.048 tokens)",
            "gpt-oss-20b (todos los expertos en RAM, prompt de 8.192 tokens)",
            "Inkling-2-Mini (caché de 8 GB, prompt de 1.024 tokens)",
            "Qwen4-35B-A3B (caché de 6 GB, prompt de 2.423 tokens)",
            "DeepSeek-V4-Flash (caché de 8 GB, prompt de 2.048 tokens)",
            "Mistral 5 Nano (caché de 8,3 GB, prompt de 1.016 tokens)"
          ]
        }
      ],
      footnote: "gpt-oss-20b cabe en RAM. Los demás modelos cargan expertos en streaming desde el SSD hacia la caché."
    },
    streaming: {
      groups: [
        {
          title: "Velocidad de decode de DeepSeek-V4-Flash por compilación",
          sub: "Tokens por segundo en el repack oficial de 156 GB, en streaming desde SSD con 24 GB de RAM",
          bars: [
            "Enrutado consciente de caché (bono 0,32, prompt de código)",
            "Router exacto (precarga, un solo pool, codificación anticipada)",
            "Kernels paralelos (antes de la precarga)",
            "Primera compilación de streaming en GPU (caché de 8 GB)"
          ]
        },
        {
          title: "Velocidad de decode de Inkling-2-Mini con las apps habituales abiertas",
          sub: "Mediana de tokens por segundo en 3 rondas mientras otras apps presionan la RAM",
          bars: [
            "Inkling-2-Mini (monitor de memoria activo)",
            "Inkling-2-Mini (monitor de memoria desactivado)"
          ]
        },
        {
          title: "Calidad de enrutado de DeepSeek-V4-Flash",
          sub: "Respuestas correctas sobre 100 preguntas de la suite de calidad",
          bars: [
            "DeepSeek-V4-Flash (bono de caché 0,32)",
            "DeepSeek-V4-Flash (router exacto, KV caché BF16)"
          ]
        }
      ],
      footnote: "Un predictor opcional de 84 MB para DeepSeek-V4 reduce las lecturas SSD entre un 17 y un 20% y acelera el decode entre un 6,8 y un 6,9%."
    }
  }
};
