"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["fr"] = {
  metaDescription:
    "Exécutez de grands modèles mixture-of-experts sur votre Mac. Gardez les experts chauds en RAM, streamez le reste depuis votre SSD NVMe et servez les APIs Anthropic et OpenAI en local.",
  strings: {
    "nav.homeLabel": "Accueil MacInfer",
    "nav.primaryLabel": "Navigation principale",
    "nav.mobileLabel": "Navigation mobile",
    "nav.langLabel": "Langue",
    "nav.quickstart": "Démarrage rapide",
    "nav.apis": "APIs",
    "nav.calculator": "Calculateur",
    "nav.benchmarks": "Benchmarks",
    "nav.models": "Modèles",
    "nav.docs": "Docs",
    "nav.github": "GitHub",
    "nav.menu": "Menu",
    "nav.close": "Fermer",
    "ui.copy": "Copier",
    "ui.copied": "Copié",
    "hero.title": "Exécutez des modèles MoE de pointe sur votre Mac",
    "hero.lead":
      "Gardez les experts les plus utilisés en RAM unifiée, streamez le reste depuis votre SSD NVMe et exécutez les checkpoints officiels tels quels. Aucune API cloud, aucune requantification et un cache d'experts qui rend de la RAM aux autres applications.",
    "hero.ctaStart": "Démarrer",
    "hero.ctaSize": "Dimensionner votre Mac",
    "hero.proof1Val": "284B sur 24 Go de RAM",
    "hero.proof1Desc": "DeepSeek-V4-Flash (156 Go) à 7,7 tok/s exact, 10,0 tok/s avec routage sensible au cache",
    "hero.proof2Val": "Zéro requantification",
    "hero.proof2Desc": "Checkpoints officiels 4 et 8 bits vérifiés octet par octet",
    "hero.proof3Val": "APIs Anthropic et OpenAI",
    "hero.tabChat": "Chat terminal",
    "hero.tabServe": "Serveur API local",
    "hero.tabRepack": "Préparer un modèle",
    "qs.title": "Démarrage rapide",
    "server.title": "APIs locales pour agents de code et applications",
    "server.colApi": "API",
    "server.colRoute": "Route",
    "server.colUsedBy": "Utilisé par",
    "server.usedOpenai": "fx, apps basées sur le SDK OpenAI",
    "server.codeTitle": "Servir Qwen4-35B-A3B et envoyer une requête",
    "why.title": "Pourquoi MacInfer",
    "why.lead": "MacInfer exécute de grands modèles ouverts sur votre Mac. Vous ne payez rien au token et vos prompts ne quittent jamais votre ordinateur.",
    "why.colCap": "Capacité",
    "why.colEngine": "MacInfer",
    "why.r1Title": "Modèles MoE plus grands que la RAM",
    "why.r1Desc": "Streame les experts froids depuis le SSD NVMe avec préchargement anticipé. DeepSeek-V4-Flash (156 Go) décode à 7,7 tok/s sur 24 Go.",
    "why.r2Title": "Poids officiels des checkpoints",
    "why.r2Desc": "Exécute MXFP4, NVFP4, MXFP8, FP8 et BF16 intacts. Le reconditionnement ne modifie aucune valeur.",
    "why.r3Title": "Vos données restent sur votre Mac",
    "why.r3Desc": "Aucun compte et aucune télémétrie. Le serveur local n'accepte que ce Mac, et seul le téléchargement du modèle utilise le réseau.",
    "why.r4Title": "Mac réactif sous pression mémoire",
    "why.r4Desc": "La surveillance mémoire restitue des blocs de cache de 512 Mio à 1,4 Go à macOS",
    "why.r5Title": "Intégration aux flux d'agents",
    "why.r5Desc": "APIs locales Anthropic et OpenAI avec réutilisation des prompts sur RAM + SSD",
    "calc.title": "Calculateur de dimensionnement Mac",
    "calc.lead": "Choisissez une puce, une taille de RAM unifiée et un modèle pour estimer le cache automatique d'experts et la commande recommandée",
    "calc.chip": "Puce",
    "calc.ram": "RAM unifiée",
    "calc.model": "Modèle",
    "calc.legendFixed": "Fixes + état :",
    "calc.legendCache": "Cache d'experts :",
    "calc.legendOs": "macOS + marge :",
    "calc.kvExperts": "Experts en RAM",
    "calc.kvBw": "Bande passante RAM",
    "calc.kvDisk": "Repack sur SSD",
    "calc.kvCommands": "Commandes",
    "calc.verdictLow": "Les poids fixes ({fixed} Go) laissent peu de RAM aux experts sur {ram} Go",
    "calc.verdictFull": "Tous les experts tiennent dans les {ram} Go de RAM unifiée. Zéro lecture SSD après échauffement.",
    "calc.verdictGptOss16": "Ajoutez --cache-gb 4 sur les Mac 16 Go pour laisser de la RAM à macOS et aux autres apps pendant que les experts froids arrivent du SSD",
    "calc.verdictStream": "Environ {pct} % des experts restent chauds en RAM tandis que les experts froids arrivent en streaming depuis le SSD",
    "bench.title": "Benchmarks",
    "bench.tabModels": "Modèles",
    "bench.tabStreaming": "Streaming et surveillance mémoire",
    "models.title": "Modèles pris en charge",
    "models.lead": "Sept familles MoE à poids ouverts exécutant les checkpoints officiels pour la génération de texte",
    "models.colModel": "Modèle",
    "models.colParams": "Paramètres",
    "models.colFormats": "Formats",
    "models.colRepack": "Repack",
    "models.colDecode": "Décodage (M5 Pro 24 Go)",
    "models.colPrefill": "Prefill",
    "models.gptDecode": "65 à 67 tok/s",
    "models.gptDecodeSub": "en RAM",
    "models.gptPrefill": "2 179 à 2 804 tok/s",
    "models.gptPrefillSub": "prompts 1K à 8K",
    "models.inkDecode": "24,8 à 25,0 tok/s",
    "models.inkDecodeSub": "cache 6 Go",
    "models.inkPrefillSub": "2,1 s / 1K tokens",
    "models.qwenDecode": "30,5 à 32,0 tok/s",
    "models.qwenDecodeSub": "cache 10 Go · 25,2 sur 6 Go avec bonus",
    "models.qwenPrefillSub": "4,6 s / 2,4K tokens",
    "models.dsDecodeSub": "10,0 avec bonus de cache",
    "models.dsPrefillSub": "10,4 s / 2K tokens",
    "models.gemmaDecode": "9,2 à 13,4 tok/s",
    "models.gemmaDecodeSub": "ctx 2,3K / code",
    "models.gemmaPrefill": "28 à 31 tok/s",
    "models.gemmaPrefillSub": "3,3 à 5,9 s / tour",
    "models.m5DecodeSub": "cache 8,3 Go · 20,5 avec bonus de cache",
    "models.m5PrefillSub": "7,3 s / 1K tokens",
    "footer.license": "MacInfer · Licence Apache 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "Conception",
    "footer.contributing": "Contribuer",
    "footer.security": "Sécurité",
    "footer.notices": "Mentions"
  },
  html: {
    "hero.proof3DescHtml": "Backend local <code>127.0.0.1:8740</code> pour agents de code et SDKs",
    "qs.footnoteHtml":
      'Ou lancez <code>macinfer pull</code>, <code>macinfer chat</code> ou <code>macinfer serve</code> sans argument pour choisir un modèle de manière interactive. Vous préférez compiler depuis les sources ? Suivez les instructions CMake dans le <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.fr.md" data-repo-path="blob/main/README.fr.md" data-readme-link="true" target="_blank" rel="noopener">README</a>.',
    "server.leadHtml":
      "<code>macinfer serve</code> démarre un serveur sur <code>127.0.0.1:8740</code> accessible uniquement par ce Mac. Il prend en charge trois APIs :",
    "bench.leadHtml":
      "Builds release sur Apple M5 Pro avec 24 Go de RAM (307 Go/s annoncés, 287,8 Go/s mesurés), macOS 27.2.1 et Xcode 27.3. Les barres sombres montrent MacInfer aujourd'hui. Les barres grises montrent un build précédent. Les scripts reproductibles sont dans <code>bench/</code>."
  },
  quickstart: {
    step1: {
      title: "1. Installer MacInfer",
      desc: "Installez macinfer et macinfer-repack avec Homebrew"
    },
    models: {
      inkling: [
        {
          title: "2. Télécharger Inkling-2-Mini (20 Go)",
          desc: "pull télécharge le checkpoint officiel depuis Hugging Face, vérifie chaque somme de contrôle et reconditionne les experts dans ~/.macinfer/models"
        },
        {
          title: "3. Lancer une discussion",
          desc: "Conservez l'état de la conversation entre les tours dans le terminal"
        }
      ],
      mistral5: [
        {
          title: "2. Télécharger Mistral 5 Nano (63,3 Go)",
          desc: "pull télécharge le checkpoint officiel MXFP4 et BF16 depuis Hugging Face, ignore les poids vision et MTP et reconditionne 57,9 Go de poids texte."
        },
        {
          title: "3. Lancer une discussion",
          desc: "Utilise la tokenisation Tekken v15, le dimensionnement automatique du cache et la surveillance mémoire dynamique. Passez --effort off pour répondre sans réflexion."
        }
      ],
      gemma4: [
        {
          title: "2. Télécharger Gemma 4 26B-A4B (51,6 Go)",
          desc: "pull télécharge le checkpoint BF16 officiel depuis Hugging Face, vérifie chaque fichier, ignore la tour vision et reconditionne 50,5 Go de poids texte."
        },
        {
          title: "3. Lancer une discussion",
          desc: "Utilise l'attention split-KV, le dimensionnement automatique du cache et la surveillance mémoire dynamique. Passez --effort high pour le mode réflexion."
        }
      ],
      gptoss: [
        {
          title: "2. Télécharger gpt-oss-20b (14 Go)",
          desc: "pull télécharge uniquement les fichiers MXFP4 et BF16 lus par MacInfer (13,8 sur 41,3 Go), vérifie leurs sommes de contrôle et les reconditionne"
        },
        {
          title: "3. Générer du texte",
          desc: "Tourne sur GPU par défaut. Ajoutez --cache-gb 4 sur un Mac 16 Go ou --cpu pour le calcul sur CPU."
        }
      ],
      qwen: [
        {
          title: "2. Télécharger Qwen4-35B-A3B-FP8 (60 Go)",
          desc: "pull télécharge la version FP8 officielle depuis Hugging Face, vérifie chaque somme de contrôle et la reconditionne. Le repack occupe 58,5 Go sur SSD. MacInfer refuse la version BF16 car il ne quantifie jamais les poids."
        },
        {
          title: "3. Lancer une discussion",
          desc: "Utilise le cache automatique et la surveillance mémoire. Passez --cache-bonus 0.32 pour réduire les lectures SSD sur les petits caches, ou --effort off pour des réponses sans raisonnement."
        }
      ],
      deepseek: [
        {
          title: "2. Télécharger DeepSeek-V4-Flash-0731 (167 Go)",
          desc: "pull vérifie d'abord que le SSD a assez d'espace pour le téléchargement et le repack de 156 Go. En cas d'interruption, relancez la commande pour reprendre."
        },
        {
          title: "3. Lancer une discussion",
          desc: "Utilise le cache automatique, la surveillance mémoire et --cache-bonus 0.32 (passez 0 pour un routage exact)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "Vitesse de décodage",
          sub: "Tokens par seconde pendant que le modèle rédige sa réponse",
          bars: [
            "gpt-oss-20b (tous les experts en RAM)",
            "Inkling-2-Mini (cache fixe 6 Go)",
            "Inkling-2-Mini (cache 8 Go, contexte 31,2K)",
            "Qwen4-35B-A3B (cache 10 Go)",
            "Qwen4-35B-A3B (cache 6 Go, bonus de cache 0,32, prompt 2,4K)",
            "Qwen4-35B-A3B (cache 6 Go, routeur exact, prompt 2,4K)",
            "Mistral 5 Nano (cache 8,3 Go, routeur exact)",
            "Gemma 4 26B-A4B (cache auto, tour de code chaud)",
            "DeepSeek-V4-Flash (cache 8 Go, bonus de cache 0,32)",
            "Gemma 4 26B-A4B (cache auto, contexte 2,3K, split-KV)",
            "DeepSeek-V4-Flash (cache 8 Go, routeur exact)"
          ]
        },
        {
          title: "Vitesse de prompt (prefill)",
          sub: "Tokens par seconde pendant que le modèle lit tout le prompt",
          bars: [
            "gpt-oss-20b (tous les experts en RAM, prompt 1 024 tokens)",
            "gpt-oss-20b (tous les experts en RAM, prompt 2 048 tokens)",
            "gpt-oss-20b (tous les experts en RAM, prompt 8 192 tokens)",
            "Inkling-2-Mini (cache 8 Go, prompt 1 024 tokens)",
            "Qwen4-35B-A3B (cache 6 Go, prompt 2 423 tokens)",
            "DeepSeek-V4-Flash (cache 8 Go, prompt 2 048 tokens)",
            "Mistral 5 Nano (cache 8,3 Go, prompt 1 016 tokens)"
          ]
        }
      ],
      footnote: "gpt-oss-20b tient en RAM. Les autres modèles streament leurs experts depuis le SSD vers le cache."
    },
    streaming: {
      groups: [
        {
          title: "Vitesse de décodage de DeepSeek-V4-Flash par build",
          sub: "Tokens par seconde sur le repack officiel de 156 Go, streamé depuis le SSD sur 24 Go de RAM",
          bars: [
            "Routage sensible au cache (bonus 0,32, prompt de code)",
            "Routeur exact (préchargement, pool unique, encodage anticipé)",
            "Noyaux parallèles (avant préchargement)",
            "Premier build streaming GPU (cache 8 Go)"
          ]
        },
        {
          title: "Vitesse de décodage d'Inkling-2-Mini avec vos apps habituelles ouvertes",
          sub: "Médiane en tokens par seconde sur 3 séries pendant que d'autres apps sollicitent la RAM",
          bars: [
            "Inkling-2-Mini (surveillance mémoire activée)",
            "Inkling-2-Mini (surveillance mémoire désactivée)"
          ]
        },
        {
          title: "Qualité de routage de DeepSeek-V4-Flash",
          sub: "Bonnes réponses sur 100 questions de la suite qualité",
          bars: [
            "DeepSeek-V4-Flash (bonus de cache 0,32)",
            "DeepSeek-V4-Flash (routeur exact, cache KV BF16)"
          ]
        }
      ],
      footnote: "Un prédicteur optionnel de 84 Mo pour DeepSeek-V4 réduit les lectures SSD de 17 à 20 % et accélère le décodage de 6,8 à 6,9 %."
    }
  }
};
