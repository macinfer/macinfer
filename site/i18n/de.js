"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["de"] = {
  metaDescription:
    "Führe große Mixture-of-Experts-Modelle auf deinem Mac aus. Halte heiße Experts im RAM, streame den Rest von deiner NVMe-SSD und stelle die Anthropic- und OpenAI-APIs lokal bereit.",
  strings: {
    "nav.homeLabel": "MacInfer Startseite",
    "nav.primaryLabel": "Hauptnavigation",
    "nav.mobileLabel": "Mobile Navigation",
    "nav.langLabel": "Sprache",
    "nav.quickstart": "Schnellstart",
    "nav.apis": "APIs",
    "nav.calculator": "Rechner",
    "nav.benchmarks": "Benchmarks",
    "nav.models": "Modelle",
    "nav.docs": "Doku",
    "nav.github": "GitHub",
    "nav.menu": "Menü",
    "nav.close": "Schließen",
    "ui.copy": "Kopieren",
    "ui.copied": "Kopiert",
    "hero.title": "Führe große MoE-Modelle auf deinem Mac aus",
    "hero.lead":
      "Halte heiße Experts im Unified RAM, streame den Rest von deiner NVMe-SSD und nutze offizielle Checkpoints unverändert. Keine Cloud-API, keine Neuquantisierung und ein Expert-Cache, der RAM freigibt, wenn andere Apps ihn brauchen.",
    "hero.ctaStart": "Erste Schritte",
    "hero.ctaSize": "Mac berechnen",
    "hero.proof1Val": "284B auf 24 GB RAM",
    "hero.proof1Desc": "DeepSeek-V4-Flash (156 GB) mit 7,7 tok/s exakt, 10,0 tok/s mit Cache-Routing",
    "hero.proof2Val": "Keine Neuquantisierung",
    "hero.proof2Desc": "Offizielle 4-Bit- und 8-Bit-Checkpoints Byte für Byte geprüft",
    "hero.proof3Val": "Anthropic- und OpenAI-APIs",
    "hero.tabChat": "Terminal-Chat",
    "hero.tabServe": "Lokaler API-Server",
    "hero.tabRepack": "Modell vorbereiten",
    "qs.title": "Schnellstart",
    "server.title": "Lokale APIs für Coding-Agenten und Apps",
    "server.colApi": "API",
    "server.colRoute": "Route",
    "server.colUsedBy": "Genutzt von",
    "server.usedOpenai": "fx, Apps mit dem OpenAI SDK",
    "server.codeTitle": "Qwen4-35B-A3B bereitstellen und eine Anfrage senden",
    "why.title": "Warum MacInfer",
    "why.lead": "MacInfer führt große offene Modelle auf deinem Mac aus. Du zahlst nichts pro Token, und deine Prompts verlassen deinen Computer nie.",
    "why.colCap": "Fähigkeit",
    "why.colEngine": "MacInfer",
    "why.r1Title": "MoE-Modelle größer als der RAM",
    "why.r1Desc": "Streamt kalte Experts mit vorausschauendem Prefetch von der NVMe-SSD. DeepSeek-V4-Flash (156 GB) dekodiert mit 7,7 tok/s auf 24 GB.",
    "why.r2Title": "Offizielle Checkpoint-Gewichte",
    "why.r2Desc": "Führt MXFP4, NVFP4, MXFP8, FP8 und BF16 unverändert aus. Das Repack ändert keinen einzigen Wert.",
    "why.r3Title": "Deine Daten bleiben auf deinem Mac",
    "why.r3Desc": "Kein Konto und keine Telemetrie. Der lokale Server akzeptiert nur diesen Mac, und nur der Modelldownload nutzt das Netzwerk.",
    "why.r4Title": "Flüssiger Mac unter Speicherdruck",
    "why.r4Desc": "Die Speicherüberwachung gibt 512 MiB bis 1,4 GB Cache-Blöcke an macOS zurück",
    "why.r5Title": "Integration für Agenten-Workflows",
    "why.r5Desc": "Lokale Anthropic- und OpenAI-APIs mit Prompt-Wiederverwendung in RAM + SSD",
    "calc.title": "Mac-Größenrechner",
    "calc.lead": "Wähle Chip, Unified RAM und Modell, um den automatischen Expert-Cache und den empfohlenen Befehl abzuschätzen",
    "calc.chip": "Chip",
    "calc.ram": "Unified RAM",
    "calc.model": "Modell",
    "calc.legendFixed": "Fix + Zustand:",
    "calc.legendCache": "Expert-Cache:",
    "calc.legendOs": "macOS + Reserve:",
    "calc.kvExperts": "Experts im RAM",
    "calc.kvBw": "RAM-Bandbreite",
    "calc.kvDisk": "Repack auf SSD",
    "calc.kvCommands": "Befehle",
    "calc.verdictLow": "Feste Gewichte ({fixed} GB) lassen auf {ram} GB wenig RAM für Experts",
    "calc.verdictFull": "Alle Experts passen in {ram} GB Unified RAM. Keine SSD-Lesevorgänge nach dem Aufwärmen.",
    "calc.verdictGptOss16": "Nutze --cache-gb 4 auf 16-GB-Macs, damit RAM für macOS und andere Apps bleibt, während kalte Experts von der SSD streamen",
    "calc.verdictStream": "Etwa {pct} % der Experts bleiben heiß im RAM, während kalte Experts von der SSD streamen",
    "bench.title": "Benchmarks",
    "bench.tabModels": "Modelle",
    "bench.tabStreaming": "Streaming und Speicherüberwachung",
    "models.title": "Unterstützte Modelle",
    "models.lead": "Sieben offene MoE-Modellfamilien mit offiziellen Checkpoints für Textgenerierung",
    "models.colModel": "Modell",
    "models.colParams": "Parameter",
    "models.colFormats": "Formate",
    "models.colRepack": "Repack",
    "models.colDecode": "Decode (M5 Pro 24 GB)",
    "models.colPrefill": "Prefill",
    "models.gptDecode": "65 bis 67 tok/s",
    "models.gptDecodeSub": "im RAM",
    "models.gptPrefill": "2.179 bis 2.804 tok/s",
    "models.gptPrefillSub": "1K- bis 8K-Prompts",
    "models.inkDecode": "24,8 bis 25,0 tok/s",
    "models.inkDecodeSub": "6 GB Cache",
    "models.inkPrefillSub": "2,1 s / 1K Tokens",
    "models.qwenDecode": "30,5 bis 32,0 tok/s",
    "models.qwenDecodeSub": "10 GB Cache · 25,2 auf 6 GB mit Bonus",
    "models.qwenPrefillSub": "4,6 s / 2,4K Tokens",
    "models.dsDecodeSub": "10,0 mit Cache-Bonus",
    "models.dsPrefillSub": "10,4 s / 2K Tokens",
    "models.gemmaDecode": "9,2 bis 13,4 tok/s",
    "models.gemmaDecodeSub": "2,3K Kontext / Coding",
    "models.gemmaPrefill": "28 bis 31 tok/s",
    "models.gemmaPrefillSub": "3,3 bis 5,9 s / Zug",
    "models.m5DecodeSub": "8,3 GB Cache · 20,5 mit Cache-Bonus",
    "models.m5PrefillSub": "7,3 s / 1K Tokens",
    "footer.license": "MacInfer · Apache License 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "Design",
    "footer.contributing": "Mitwirken",
    "footer.security": "Sicherheit",
    "footer.notices": "Hinweise"
  },
  html: {
    "hero.proof3DescHtml": "Lokales <code>127.0.0.1:8740</code>-Backend für Coding-Agenten und SDKs",
    "qs.footnoteHtml":
      'Oder führe <code>macinfer pull</code>, <code>macinfer chat</code> oder <code>macinfer serve</code> ohne Argumente aus, um ein Modell interaktiv auszuwählen. Lieber aus dem Quellcode bauen? Folge den CMake-Anweisungen in der <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.de.md" data-repo-path="blob/main/README.de.md" data-readme-link="true" target="_blank" rel="noopener">README</a>.',
    "server.leadHtml":
      "<code>macinfer serve</code> startet einen Server auf <code>127.0.0.1:8740</code>, den nur dieser Mac erreichen kann. Er unterstützt drei APIs:",
    "bench.leadHtml":
      "Release-Builds auf einem Apple M5 Pro mit 24 GB RAM (307 GB/s laut Spezifikation, 287,8 GB/s gemessen), macOS 27.2.1 und Xcode 27.3. Dunkle Balken zeigen MacInfer heute. Graue Balken zeigen einen älteren Build. Reproduzierbare Skripte liegen in <code>bench/</code>."
  },
  quickstart: {
    step1: {
      title: "1. MacInfer installieren",
      desc: "Installiere macinfer und macinfer-repack mit Homebrew"
    },
    models: {
      inkling: [
        {
          title: "2. Inkling-2-Mini herunterladen (20 GB)",
          desc: "pull lädt den offiziellen Checkpoint von Hugging Face herunter, prüft jede Prüfsumme und packt die gerouteten Experts in ~/.macinfer/models um"
        },
        {
          title: "3. Chat starten",
          desc: "Behält den Gesprächsverlauf über mehrere Züge im Terminal bei"
        }
      ],
      mistral5: [
        {
          title: "2. Mistral 5 Nano herunterladen (63,3 GB)",
          desc: "pull lädt den offiziellen MXFP4- und BF16-Checkpoint von Hugging Face, lässt Vision- und MTP-Gewichte weg und packt 57,9 GB Textgewichte um."
        },
        {
          title: "3. Chat starten",
          desc: "Nutzt Tekken-v15-Tokenisierung, automatische Cache-Größe und dynamische Speicherüberwachung. Übergib --effort off für Antworten ohne Denkmodus."
        }
      ],
      gemma4: [
        {
          title: "2. Gemma 4 26B-A4B herunterladen (51,6 GB)",
          desc: "pull lädt den offiziellen BF16-Checkpoint von Hugging Face, prüft jede Datei, lässt den Vision-Teil weg und packt 50,5 GB Textgewichte um."
        },
        {
          title: "3. Chat starten",
          desc: "Nutzt Split-KV-Attention, automatische Cache-Größe und dynamische Speicherüberwachung. Übergib --effort high für den Denkmodus."
        }
      ],
      gptoss: [
        {
          title: "2. gpt-oss-20b herunterladen (14 GB)",
          desc: "pull lädt nur die MXFP4- und BF16-Dateien herunter, die MacInfer liest (13,8 von 41,3 GB), prüft ihre Prüfsummen und packt sie um"
        },
        {
          title: "3. Text generieren",
          desc: "Läuft standardmäßig auf der GPU. Nutze --cache-gb 4 auf 16-GB-Macs oder --cpu für CPU-Berechnung."
        }
      ],
      qwen: [
        {
          title: "2. Qwen4-35B-A3B-FP8 herunterladen (60 GB)",
          desc: "pull lädt das offizielle FP8-Release von Hugging Face, prüft jede Prüfsumme und packt es um. Das Repack belegt 58,5 GB SSD-Speicher. MacInfer lehnt BF16 ab, weil es Gewichte nie quantisiert."
        },
        {
          title: "3. Chat starten",
          desc: "Nutzt automatische Cache-Größe und Speicherüberwachung. Übergib --cache-bonus 0.32 für weniger SSD-Zugriffe bei kleinerem Cache oder --effort off für Antworten ohne Reasoning."
        }
      ],
      deepseek: [
        {
          title: "2. DeepSeek-V4-Flash-0731 herunterladen (167 GB)",
          desc: "pull prüft zuerst, ob die SSD genug Platz für den Download und das 156-GB-Repack hat. Bei Abbruch einfach den Befehl erneut starten, um fortzusetzen."
        },
        {
          title: "3. Chat starten",
          desc: "Nutzt automatische Cache-Größe, Speicherüberwachung und --cache-bonus 0.32 (0 für exaktes Routing)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "Decode-Geschwindigkeit",
          sub: "Tokens pro Sekunde während das Modell seine Antwort schreibt",
          bars: [
            "gpt-oss-20b (alle Experts im RAM)",
            "Inkling-2-Mini (fester 6-GB-Cache)",
            "Inkling-2-Mini (8-GB-Cache, 31,2K Kontext)",
            "Qwen4-35B-A3B (10-GB-Cache)",
            "Qwen4-35B-A3B (6-GB-Cache, Cache-Bonus 0,32, 2,4K Prompt)",
            "Qwen4-35B-A3B (6-GB-Cache, exakter Router, 2,4K Prompt)",
            "Mistral 5 Nano (8,3-GB-Cache, exakter Router)",
            "Gemma 4 26B-A4B (Auto-Cache, warmer Coding-Zug)",
            "DeepSeek-V4-Flash (8-GB-Cache, Cache-Bonus 0,32)",
            "Gemma 4 26B-A4B (Auto-Cache, 2,3K Kontext, Split-KV)",
            "DeepSeek-V4-Flash (8-GB-Cache, exakter Router)"
          ]
        },
        {
          title: "Prompt-Geschwindigkeit (Prefill)",
          sub: "Tokens pro Sekunde während das Modell den gesamten Prompt liest",
          bars: [
            "gpt-oss-20b (alle Experts im RAM, 1.024-Token-Prompt)",
            "gpt-oss-20b (alle Experts im RAM, 2.048-Token-Prompt)",
            "gpt-oss-20b (alle Experts im RAM, 8.192-Token-Prompt)",
            "Inkling-2-Mini (8-GB-Cache, 1.024-Token-Prompt)",
            "Qwen4-35B-A3B (6-GB-Cache, 2.423-Token-Prompt)",
            "DeepSeek-V4-Flash (8-GB-Cache, 2.048-Token-Prompt)",
            "Mistral 5 Nano (8,3-GB-Cache, 1.016-Token-Prompt)"
          ]
        }
      ],
      footnote: "gpt-oss-20b passt in den RAM. Die anderen Modelle streamen Experts von der SSD in den Cache."
    },
    streaming: {
      groups: [
        {
          title: "DeepSeek-V4-Flash Decode-Geschwindigkeit nach Build",
          sub: "Tokens pro Sekunde auf dem offiziellen 156-GB-Repack, von SSD gestreamt bei 24 GB RAM",
          bars: [
            "Cache-bewusstes Routing (Cache-Bonus 0,32, Coding-Prompt)",
            "Exakter Router (Prefetch, ein Pool, vorausgehendes Encoding)",
            "Parallele Kernels (vor Prefetch)",
            "Erster GPU-Streaming-Build (8-GB-Cache)"
          ]
        },
        {
          title: "Inkling-2-Mini Decode-Geschwindigkeit bei üblichen offenen Apps",
          sub: "Median in Tokens pro Sekunde aus 3 Durchläufen unter RAM-Druck anderer Apps",
          bars: [
            "Inkling-2-Mini (Speicherüberwachung an)",
            "Inkling-2-Mini (Speicherüberwachung aus)"
          ]
        },
        {
          title: "DeepSeek-V4-Flash Routing-Qualität",
          sub: "Richtige Antworten aus 100 Fragen der Qualitätssuite",
          bars: [
            "DeepSeek-V4-Flash (Cache-Bonus 0,32)",
            "DeepSeek-V4-Flash (exakter Router, BF16-KV-Cache)"
          ]
        }
      ],
      footnote: "Ein optionaler 84-MB-Prädiktor für DeepSeek-V4 senkt SSD-Lesezugriffe um 17 bis 20 % und beschleunigt Decode um 6,8 bis 6,9 %."
    }
  }
};
