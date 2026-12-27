"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["it"] = {
  metaDescription:
    "Esegui grandi modelli mixture-of-experts sul tuo Mac. Mantieni gli expert caldi in RAM, carica il resto in streaming dall'SSD NVMe e servi le API Anthropic e OpenAI in locale.",
  strings: {
    "nav.homeLabel": "Home di MacInfer",
    "nav.primaryLabel": "Navigazione principale",
    "nav.mobileLabel": "Navigazione mobile",
    "nav.langLabel": "Lingua",
    "nav.quickstart": "Avvio rapido",
    "nav.apis": "API",
    "nav.calculator": "Calcolatore",
    "nav.benchmarks": "Benchmark",
    "nav.models": "Modelli",
    "nav.docs": "Documentazione",
    "nav.github": "GitHub",
    "nav.menu": "Menu",
    "nav.close": "Chiudi",
    "ui.copy": "Copia",
    "ui.copied": "Copiato",
    "hero.title": "Esegui modelli MoE di frontiera sul tuo Mac",
    "hero.lead":
      "Mantieni gli expert più usati nella RAM unificata, carica il resto in streaming dall'SSD NVMe ed esegui i checkpoint ufficiali senza modifiche. Nessuna API cloud, nessuna ri-quantizzazione e una cache di expert che restituisce RAM quando serve ad altre app.",
    "hero.ctaStart": "Per iniziare",
    "hero.ctaSize": "Dimensiona il tuo Mac",
    "hero.proof1Val": "284B su 24 GB di RAM",
    "hero.proof1Desc": "DeepSeek-V4-Flash (156 GB) a 7,7 tok/s esatti, 10,0 tok/s con routing cache-aware",
    "hero.proof2Val": "Zero ri-quantizzazione",
    "hero.proof2Desc": "Checkpoint ufficiali a 4 e 8 bit verificati byte per byte",
    "hero.proof3Val": "API Anthropic e OpenAI",
    "hero.tabChat": "Chat da terminale",
    "hero.tabServe": "Server API locale",
    "hero.tabRepack": "Prepara modello",
    "qs.title": "Avvio rapido",
    "server.title": "API locali per agenti di coding e app",
    "server.colApi": "API",
    "server.colRoute": "Percorso",
    "server.colUsedBy": "Usata da",
    "server.usedOpenai": "fx, app basate sull'OpenAI SDK",
    "server.codeTitle": "Avvia Qwen4-35B-A3B e invia una richiesta",
    "why.title": "Perché MacInfer",
    "why.lead": "MacInfer esegue grandi modelli open sul tuo Mac. Non paghi nulla per token e i tuoi prompt non lasciano mai il tuo computer.",
    "why.colCap": "Capacità",
    "why.colEngine": "MacInfer",
    "why.r1Title": "Modelli MoE più grandi della RAM",
    "why.r1Desc": "Carica in streaming gli expert freddi dall'SSD NVMe con prefetch anticipato. DeepSeek-V4-Flash (156 GB) decodifica a 7,7 tok/s su 24 GB.",
    "why.r2Title": "Pesi ufficiali dei checkpoint",
    "why.r2Desc": "Esegue MXFP4, NVFP4, MXFP8, FP8 e BF16 senza modifiche. Il repack non altera mai un valore.",
    "why.r3Title": "I tuoi dati restano sul tuo Mac",
    "why.r3Desc": "Nessun account e nessuna telemetria. Il server locale accetta connessioni solo da questo Mac e solo il download del modello usa la rete.",
    "why.r4Title": "Mac reattivo sotto pressione di memoria",
    "why.r4Desc": "Il controllo della memoria restituisce blocchi di cache da 512 MiB a 1,4 GB a macOS",
    "why.r5Title": "Integrazione con gli agenti",
    "why.r5Desc": "API locali Anthropic e OpenAI con riutilizzo dei prompt su RAM + SSD",
    "calc.title": "Calcolatore per il tuo Mac",
    "calc.lead": "Scegli chip, RAM unificata e modello per stimare la cache automatica degli expert e il comando consigliato",
    "calc.chip": "Chip",
    "calc.ram": "RAM unificata",
    "calc.model": "Modello",
    "calc.legendFixed": "Fissi + stato:",
    "calc.legendCache": "Cache expert:",
    "calc.legendOs": "macOS + margine:",
    "calc.kvExperts": "Expert in RAM",
    "calc.kvBw": "Banda RAM",
    "calc.kvDisk": "Repack su SSD",
    "calc.kvCommands": "Comandi",
    "calc.verdictLow": "I pesi fissi ({fixed} GB) lasciano poca RAM agli expert su {ram} GB",
    "calc.verdictFull": "Tutti gli expert entrano nella RAM unificata su {ram} GB. Zero letture SSD dopo il riscaldamento.",
    "calc.verdictGptOss16": "Passa --cache-gb 4 sui Mac da 16 GB per lasciare RAM a macOS e alle altre app mentre gli expert freddi arrivano dall'SSD",
    "calc.verdictStream": "Circa il {pct}% degli expert resta in RAM mentre gli expert freddi arrivano in streaming dall'SSD",
    "bench.title": "Benchmark",
    "bench.tabModels": "Modelli",
    "bench.tabStreaming": "Streaming e controllo memoria",
    "models.title": "Modelli supportati",
    "models.lead": "Sette famiglie MoE con pesi aperti che eseguono checkpoint ufficiali per la generazione di testo",
    "models.colModel": "Modello",
    "models.colParams": "Parametri",
    "models.colFormats": "Formati",
    "models.colRepack": "Repack",
    "models.colDecode": "Decode (M5 Pro 24 GB)",
    "models.colPrefill": "Prefill",
    "models.gptDecode": "65 - 67 tok/s",
    "models.gptDecodeSub": "in RAM",
    "models.gptPrefill": "2.179 - 2.804 tok/s",
    "models.gptPrefillSub": "prompt 1K - 8K",
    "models.inkDecode": "24,8 - 25,0 tok/s",
    "models.inkDecodeSub": "cache 6 GB",
    "models.inkPrefillSub": "2,1 s / 1K token",
    "models.qwenDecode": "30,5 - 32,0 tok/s",
    "models.qwenDecodeSub": "cache 10 GB · 25,2 su 6 GB con bonus",
    "models.qwenPrefillSub": "4,6 s / 2,4K token",
    "models.dsDecodeSub": "10,0 con bonus cache",
    "models.dsPrefillSub": "10,4 s / 2K token",
    "models.gemmaDecode": "9,2 - 13,4 tok/s",
    "models.gemmaDecodeSub": "contesto 2,3K / coding",
    "models.gemmaPrefill": "28 - 31 tok/s",
    "models.gemmaPrefillSub": "3,3 - 5,9 s / turno",
    "models.m5DecodeSub": "cache 8,3 GB · 20,5 con bonus cache",
    "models.m5PrefillSub": "7,3 s / 1K token",
    "footer.license": "MacInfer · Licenza Apache 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "Design",
    "footer.contributing": "Contribuire",
    "footer.security": "Sicurezza",
    "footer.notices": "Note legali"
  },
  html: {
    "hero.proof3DescHtml": "Backend locale <code>127.0.0.1:8740</code> per agenti di coding e SDK",
    "qs.footnoteHtml":
      'Oppure esegui <code>macinfer pull</code>, <code>macinfer chat</code> o <code>macinfer serve</code> senza argomenti per scegliere un modello in modo interattivo. Preferisci compilare da sorgente? Segui le istruzioni CMake nel <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.it.md" data-repo-path="blob/main/README.it.md" data-readme-link="true" target="_blank" rel="noopener">README</a>.',
    "server.leadHtml":
      "<code>macinfer serve</code> avvia un server su <code>127.0.0.1:8740</code> raggiungibile solo da questo Mac. Supporta tre API:",
    "bench.leadHtml":
      "Build release su Apple M5 Pro con 24 GB di RAM (307 GB/s nominali, 287,8 GB/s misurati), macOS 27.2.1 e Xcode 27.3. Le barre scure mostrano MacInfer oggi. Le barre grigie mostrano una build precedente. Gli script riproducibili sono in <code>bench/</code>."
  },
  quickstart: {
    step1: {
      title: "1. Installa MacInfer",
      desc: "Installa macinfer e macinfer-repack con Homebrew"
    },
    models: {
      inkling: [
        {
          title: "2. Scarica Inkling-2-Mini (20 GB)",
          desc: "pull scarica il checkpoint ufficiale da Hugging Face, verifica ogni checksum e impacchetta gli expert in ~/.macinfer/models"
        },
        {
          title: "3. Avvia una chat",
          desc: "Mantieni lo stato della conversazione tra un turno e l'altro nel terminale"
        }
      ],
      mistral5: [
        {
          title: "2. Scarica Mistral 5 Nano (63,3 GB)",
          desc: "pull scarica il checkpoint ufficiale MXFP4 e BF16 da Hugging Face, scarta i pesi vision e MTP e impacchetta 57,9 GB di pesi testuali."
        },
        {
          title: "3. Avvia una chat",
          desc: "Usa tokenizzazione Tekken v15, dimensionamento automatico della cache e controllo dinamico della memoria. Passa --effort off per risposte senza ragionamento."
        }
      ],
      gemma4: [
        {
          title: "2. Scarica Gemma 4 26B-A4B (51,6 GB)",
          desc: "pull scarica il checkpoint BF16 ufficiale da Hugging Face, controlla ogni file, scarta il ramo vision e impacchetta 50,5 GB di pesi testuali."
        },
        {
          title: "3. Avvia una chat",
          desc: "Usa attenzione split-KV, dimensionamento automatico della cache e controllo dinamico della memoria. Passa --effort high per la modalità di ragionamento."
        }
      ],
      gptoss: [
        {
          title: "2. Scarica gpt-oss-20b (14 GB)",
          desc: "pull scarica solo i file MXFP4 e BF16 letti da MacInfer (13,8 su 41,3 GB), confronta i checksum e li impacchetta"
        },
        {
          title: "3. Genera testo",
          desc: "Gira su GPU per default. Aggiungi --cache-gb 4 su Mac da 16 GB oppure --cpu per il calcolo su CPU."
        }
      ],
      qwen: [
        {
          title: "2. Scarica Qwen4-35B-A3B-FP8 (60 GB)",
          desc: "pull scarica il rilascio FP8 ufficiale da Hugging Face, verifica ogni checksum e lo impacchetta. Il repack occupa 58,5 GB su SSD. MacInfer rifiuta il rilascio BF16 perché non quantizza mai i pesi."
        },
        {
          title: "3. Avvia una chat",
          desc: "Usa cache automatica e controllo della memoria. Passa --cache-bonus 0.32 per ridurre le letture SSD con cache piccole, oppure --effort off per risposte senza ragionamento."
        }
      ],
      deepseek: [
        {
          title: "2. Scarica DeepSeek-V4-Flash-0731 (167 GB)",
          desc: "pull verifica prima che l'SSD abbia spazio per il download e il repack da 156 GB. Se il download si interrompe, riesegui il comando per riprendere da dove era rimasto."
        },
        {
          title: "3. Avvia una chat",
          desc: "Usa cache automatica, controllo della memoria e --cache-bonus 0.32 (passa 0 per il routing esatto)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "Velocità di decode",
          sub: "Token al secondo mentre il modello scrive la risposta",
          bars: [
            "gpt-oss-20b (tutti gli expert in RAM)",
            "Inkling-2-Mini (cache fissa 6 GB)",
            "Inkling-2-Mini (cache 8 GB, contesto 31,2K)",
            "Qwen4-35B-A3B (cache 10 GB)",
            "Qwen4-35B-A3B (cache 6 GB, bonus cache 0,32, prompt 2,4K)",
            "Qwen4-35B-A3B (cache 6 GB, router esatto, prompt 2,4K)",
            "Mistral 5 Nano (cache 8,3 GB, router esatto)",
            "Gemma 4 26B-A4B (cache auto, turno coding caldo)",
            "DeepSeek-V4-Flash (cache 8 GB, bonus cache 0,32)",
            "Gemma 4 26B-A4B (cache auto, contesto 2,3K, split-KV)",
            "DeepSeek-V4-Flash (cache 8 GB, router esatto)"
          ]
        },
        {
          title: "Velocità di prompt (prefill)",
          sub: "Token al secondo mentre il modello legge l'intero prompt",
          bars: [
            "gpt-oss-20b (tutti gli expert in RAM, prompt 1.024 token)",
            "gpt-oss-20b (tutti gli expert in RAM, prompt 2.048 token)",
            "gpt-oss-20b (tutti gli expert in RAM, prompt 8.192 token)",
            "Inkling-2-Mini (cache 8 GB, prompt 1.024 token)",
            "Qwen4-35B-A3B (cache 6 GB, prompt 2.423 token)",
            "DeepSeek-V4-Flash (cache 8 GB, prompt 2.048 token)",
            "Mistral 5 Nano (cache 8,3 GB, prompt 1.016 token)"
          ]
        }
      ],
      footnote: "gpt-oss-20b entra interamente in RAM. Gli altri modelli caricano gli expert in streaming dall'SSD nella cache."
    },
    streaming: {
      groups: [
        {
          title: "Velocità di decode di DeepSeek-V4-Flash per build",
          sub: "Token al secondo sul repack ufficiale da 156 GB, in streaming da SSD su 24 GB di RAM",
          bars: [
            "Routing cache-aware (bonus cache 0,32, prompt coding)",
            "Router esatto (prefetch, pool unico, encode anticipato)",
            "Kernel paralleli (prima del prefetch)",
            "Prima build streaming GPU (cache 8 GB)"
          ]
        },
        {
          title: "Velocità di decode di Inkling-2-Mini con le app abituali aperte",
          sub: "Mediana in token al secondo su 3 round mentre altre app mettono pressione sulla RAM",
          bars: [
            "Inkling-2-Mini (controllo memoria attivo)",
            "Inkling-2-Mini (controllo memoria disattivo)"
          ]
        },
        {
          title: "Qualità di routing di DeepSeek-V4-Flash",
          sub: "Risposte corrette su 100 domande della suite di qualità",
          bars: [
            "DeepSeek-V4-Flash (bonus cache 0,32)",
            "DeepSeek-V4-Flash (router esatto, KV cache BF16)"
          ]
        }
      ],
      footnote: "Un predittore opzionale da 84 MB per DeepSeek-V4 riduce le letture SSD del 17 - 20% e accelera il decode del 6,8 - 6,9%."
    }
  }
};
