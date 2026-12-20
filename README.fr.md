<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Dernière version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Licence Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 ou plus récent">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Sponsoriser"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · Français · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer exécute de grands modèles de langage ouverts sur votre Mac. Aucun service cloud ni compte n'est requis, et vos prompts restent sur votre ordinateur.

MacInfer est conçu pour les modèles mixture-of-experts. Un modèle de ce type divise ses connaissances en de nombreuses petites parties, appelées experts. Pour chaque token (un mot ou une partie de mot), il n'utilise que quelques experts. MacInfer garde en RAM les experts les plus sollicités. Si le modèle a besoin d'un autre expert, MacInfer le lit depuis le SSD. Votre Mac peut ainsi exécuter un modèle bien plus grand que sa mémoire.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B explique les modèles mixture-of-experts, puis réécrit son code NumPy en PyTorch. Il fonctionne en temps réel sur un Mac équipé d'un M5 Pro et de 24 Go de RAM. La première réponse démarre avec un cache d'experts vide à 10 tokens par seconde, et la seconde atteint 17.

## Démarrage rapide

Vous avez besoin d'un Mac avec Apple silicon, M2 ou plus récent, et macOS 27.2 ou plus récent.

1. Installez MacInfer avec Homebrew :

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Téléchargez Qwen4-35B-A3B. La commande vérifie chaque fichier et prépare le modèle pour MacInfer. Il faut environ 120 Go d'espace libre sur le SSD :

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Lancez une discussion :

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

Lancez `macinfer pull` ou `macinfer chat` sans argument pour choisir un modèle de manière interactive sur votre Mac. Le sélecteur vérifie votre RAM et l'espace libre sur le SSD.

## Pourquoi MacInfer

Vous ne payez rien au token, et vos prompts ne quittent jamais votre ordinateur.

- De grands modèles sur des Mac courants. Un MacBook Pro avec 24 Go de RAM exécute DeepSeek-V4-Flash, un modèle de 156 Go, à 7,7 tokens par seconde.
- Les poids officiels, inchangés. MacInfer exécute les fichiers publiés par les auteurs du modèle, sans les convertir vers un format numérique plus petit.
- Vos données restent sur votre Mac. Aucun compte n'est nécessaire, le serveur local n'accepte que les connexions de votre Mac et MacInfer n'envoie aucune télémétrie. Seul le téléchargement du modèle utilise le réseau.
- Un Mac qui reste fluide. Si d'autres applications ont besoin de mémoire, MacInfer rend de la RAM à macOS.
- Vos propres outils. Les agents de code comme Claude Code, Codex, fx, OpenCode, Pi et Zed peuvent utiliser le modèle via le serveur local.

## Modèles

MacInfer prend aujourd'hui en charge sept familles de modèles ouverts. Chaque modèle demande environ le double de sa taille en espace libre sur le SSD lors de la préparation. Les six premiers fonctionnent sur un Mac de 24 Go :

- Inkling-2-Mini de Thinking Machines (20 Go) est petit et rapide pour les agents de code.
- Qwen4-35B-A3B de Qwen (59 Go) est un modèle de code qui fonctionne bien en streaming depuis le SSD.
- Mistral 5 Nano de Mistral AI (58 Go) est un modèle hybride de 95B qui fonctionne en streaming depuis le SSD.
- Gemma 4 26B-A4B de Google (51 Go) est un modèle généraliste qui fonctionne en streaming depuis le SSD.
- DeepSeek-V4-Flash de DeepSeek (156 Go) est un modèle de 284B qui fonctionne en streaming depuis le SSD.
- gpt-oss-20b d'OpenAI (14 Go) tient en RAM et répond vite aux prompts simples.
- Mistral 5 Flash de Mistral AI (248 Go) fonctionne au mieux sur les Mac disposant de 64 Go de RAM ou plus.
- GLM-5.3-Flash de Zhipu AI (320 Go) fonctionne au mieux sur les Mac disposant de 128 Go de RAM ou plus.

D'autres familles ont des [issues de suivi](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Consultez le [guide utilisateur](docs/usage.md) pour les tailles exactes, les formats de poids et les vitesses.

## Utiliser MacInfer avec des agents de code

`macinfer serve` démarre un serveur local sur `http://127.0.0.1:8740`. Il gère l'Anthropic Messages API ainsi que les APIs OpenAI Chat Completions et Responses.

1. Démarrez le serveur avec un nom ou un dossier de modèle :

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   Vous pouvez aussi lancer `macinfer serve` sans argument pour choisir un modèle et afficher les commandes de configuration prêtes à copier pour votre agent de code. Sans `--api-key-file`, le serveur accepte n'importe quelle clé API, comme `macinfer`. Seul ce Mac peut s'y connecter.

2. Connectez votre agent de code. Pour lancer Claude Code dans une seconde fenêtre Terminal, exécutez :

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. Pour un autre agent de code, utilisez son URL de base et son fichier de configuration dans le tableau ci-dessous. Suivez chaque lien pour l'extrait de configuration complet :

| Agent de code | État | URL de base | Configuration |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Testé | `http://127.0.0.1:8740` | Variables shell (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Testé | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Testé | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Testé | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Testé | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Testé | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Documenté | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Documenté | `http://127.0.0.1:8740` | `settings.json` de Zed |

Consultez [docs/coding-agents.md](docs/coding-agents.md) pour des fichiers de configuration prêts à copier, et le [guide utilisateur](docs/usage.md#local-api-server) pour les clés API et les exemples directs avec `curl`.

## Contribuer

MacInfer est open source et toute contribution est la bienvenue. Voici quelques pistes pour commencer :

- Porter une nouvelle famille de modèles. Chaque [issue de suivi](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) découpe le portage en étapes réalisables par une seule personne.
- Lancer `macinfer bench` sur votre Mac et publier le résultat dans la [discussion sur les benchmarks](https://github.com/macinfer/macinfer/discussions/14).
- Essayer MacInfer avec votre agent de code et signaler ce qui fonctionne et ce qui échoue.

Lisez [CONTRIBUTING.md](CONTRIBUTING.md) avant d'ouvrir une pull request. Si vous utilisez des outils d'IA, lisez aussi la [politique d'utilisation de l'IA](AI_POLICY.md).

Si MacInfer vous est utile, vous pouvez soutenir son développement sur [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe).

## En savoir plus

- La [page du projet](https://macinfer.github.io/macinfer/?lang=fr) propose une vue d'ensemble et un calculateur pour dimensionner un modèle sur votre Mac.
- Le [guide utilisateur](docs/usage.md) détaille toutes les commandes, le serveur, l'utilisation mémoire et la compilation depuis les sources.
- Le [document de conception](docs/design.md) et les [décisions d'architecture (ADR)](docs/adr/) expliquent le fonctionnement du moteur.
- [SECURITY.md](SECURITY.md) indique comment signaler une faille de sécurité, et [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) présente les règles de la communauté.
- MacInfer est distribué sous licence [Apache License 2.0](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) recense le code amont, les données de test et les dépendances de compilation.
