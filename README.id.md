<h1 align="center"><img src="site/brand/macinfer-logo-white.svg" alt="MacInfer" width="420"></h1>

<p align="center">
  <a href="https://github.com/macinfer/macinfer/actions/workflows/ci.yml"><img src="https://github.com/macinfer/macinfer/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/macinfer/macinfer/releases/latest"><img src="https://img.shields.io/github/v/release/macinfer/macinfer" alt="Rilis terbaru"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Lisensi Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Apple%20silicon-M2%20or%20later-black?logo=apple" alt="Apple silicon M2 atau lebih baru">
  <a href="https://github.com/sponsors/JonathanBerhe"><img src="https://img.shields.io/badge/sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors" alt="Sponsor"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · Bahasa Indonesia · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

MacInfer menjalankan model bahasa terbuka berukuran besar di Mac Anda. Tidak perlu layanan cloud maupun akun, dan prompt Anda tetap berada di komputer Anda.

MacInfer dibuat untuk model mixture-of-experts. Model seperti ini membagi pengetahuannya menjadi banyak bagian kecil yang disebut expert. Untuk setiap token (satu kata atau bagian dari kata), model hanya memakai beberapa expert. MacInfer menyimpan expert yang paling sering dipakai di RAM. Jika model membutuhkan expert lain, MacInfer membacanya dari SSD. Dengan begitu, Mac Anda dapat menjalankan model yang jauh lebih besar daripada memorinya.

https://github.com/user-attachments/assets/bb7dbb70-cd47-4b22-a742-ffbb1593cef9

Qwen4-35B-A3B menjelaskan model mixture-of-experts, lalu menulis ulang kode NumPy miliknya ke PyTorch. Model ini berjalan secara real time di Mac dengan M5 Pro dan 24 GB RAM. Jawaban pertama dimulai dengan cache expert kosong pada 10 token per detik, dan jawaban kedua mencapai 17.

## Mulai cepat

Anda memerlukan Mac dengan Apple silicon, M2 atau lebih baru, serta macOS 27.2 atau lebih baru.

1. Pasang MacInfer dengan Homebrew:

   ```bash
   brew install macinfer/tap/macinfer
   ```

2. Unduh Qwen4-35B-A3B. Perintah ini memeriksa setiap file dan menyiapkan model untuk MacInfer. Anda memerlukan sekitar 120 GB ruang SSD kosong:

   ```bash
   macinfer pull qwen4-35b-a3b-fp8
   ```

3. Mulai obrolan:

   ```bash
   macinfer chat qwen4-35b-a3b-fp8
   ```

Jalankan `macinfer pull` atau `macinfer chat` tanpa argumen untuk memilih model secara interaktif di Mac Anda. Pemilih memeriksa RAM dan ruang SSD kosong Anda.

## Mengapa MacInfer

Anda tidak membayar per token, dan prompt Anda tidak pernah meninggalkan komputer Anda.

- Model besar di Mac biasa. MacBook Pro dengan 24 GB RAM menjalankan DeepSeek-V4-Flash, model 156 GB, pada kecepatan 7,7 token per detik.
- Bobot resmi tanpa diubah. MacInfer menjalankan file yang diterbitkan pembuat model, tanpa konversi ke format angka yang lebih kecil.
- Data Anda tetap di Mac Anda. Tidak perlu akun, server lokal hanya menerima koneksi dari Mac Anda, dan MacInfer tidak mengirim telemetri apa pun. Hanya pengunduhan model yang menggunakan jaringan.
- Mac tetap nyaman dipakai. Jika aplikasi lain membutuhkan memori, MacInfer mengembalikan RAM ke macOS.
- Gunakan alat favorit Anda. Agen coding seperti Claude Code, Codex, fx, OpenCode, Pi, dan Zed dapat memakai model melalui server lokal.

## Model

Saat ini MacInfer menjalankan tujuh keluarga model terbuka. Setiap model membutuhkan ruang SSD kosong sekitar dua kali ukurannya selama penyiapan. Enam model pertama berjalan di Mac 24 GB:

- Inkling-2-Mini dari Thinking Machines (20 GB) kecil dan cepat untuk agen coding.
- Qwen4-35B-A3B dari Qwen (59 GB) adalah model coding yang streaming dengan baik dari SSD.
- Mistral 5 Nano dari Mistral AI (58 GB) adalah model hibrida 95B yang streaming dari SSD.
- Gemma 4 26B-A4B dari Google (51 GB) adalah model umum yang streaming dari SSD.
- DeepSeek-V4-Flash dari DeepSeek (156 GB) adalah model 284B yang streaming dari SSD.
- gpt-oss-20b dari OpenAI (14 GB) muat sepenuhnya di RAM dan menjawab prompt tunggal dengan cepat.
- Mistral 5 Flash dari Mistral AI (248 GB) berjalan paling baik di Mac dengan RAM 64 GB atau lebih.
- GLM-5.3-Flash dari Zhipu AI (320 GB) berjalan paling baik di Mac dengan RAM 128 GB atau lebih.

Keluarga model lainnya tersedia di [issue pelacakan](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). Baca [panduan pengguna](docs/usage.md) untuk ukuran pasti, format bobot, dan kecepatan.

## Menggunakan MacInfer dengan agen coding

`macinfer serve` menjalankan server lokal di `http://127.0.0.1:8740`. Server ini mendukung Anthropic Messages API serta OpenAI Chat Completions dan Responses API.

1. Jalankan server dengan nama atau folder model:

   ```bash
   macinfer serve qwen4-35b-a3b-fp8
   ```

   Anda juga dapat menjalankan `macinfer serve` tanpa argumen untuk memilih model dan mencetak perintah konfigurasi siap salin untuk agen coding Anda. Tanpa `--api-key-file`, server menerima kunci API apa saja, seperti `macinfer`. Hanya Mac ini yang dapat terhubung ke server tersebut.

2. Hubungkan agen coding Anda. Untuk menjalankan Claude Code di jendela Terminal kedua, jalankan:

   ```bash
   export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
   export ANTHROPIC_API_KEY=macinfer
   export ANTHROPIC_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b-fp8
   export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b-fp8
   claude
   ```

3. Untuk agen coding lain, gunakan base URL dan file konfigurasi dari tabel di bawah. Ikuti setiap tautan untuk cuplikan konfigurasi lengkap:

| Agen coding | Status | Base URL | Konfigurasi |
| --- | --- | --- | --- |
| [Claude Code](docs/coding-agents.md#claude-code-tested) | Teruji | `http://127.0.0.1:8740` | Variabel shell (`ANTHROPIC_*`) |
| [Codex](docs/coding-agents.md#codex-tested) | Teruji | `http://127.0.0.1:8740/v1` | `~/.codex/config.toml` |
| [fx](docs/coding-agents.md#fx-tested) | Teruji | `http://127.0.0.1:8740/v1` | `~/.fx/settings.json` |
| [Pi](docs/coding-agents.md#pi-tested) | Teruji | `http://127.0.0.1:8740` | `~/.pi/agent/models.json` |
| [OpenCode](docs/coding-agents.md#opencode-tested) | Teruji | `http://127.0.0.1:8740/v1` | `opencode.json` |
| [DeepSeek Harness](docs/coding-agents.md#deepseek-harness-desktop-app-tested) | Teruji | `http://127.0.0.1:8740` | `cordis.patch.yml` |
| [Kilo Code](docs/coding-agents.md#kilo-code) | Terdokumentasi | `http://127.0.0.1:8740/v1` | `kilo.json` |
| [Zed](docs/coding-agents.md#zed) | Terdokumentasi | `http://127.0.0.1:8740` | `settings.json` Zed |

Baca [docs/coding-agents.md](docs/coding-agents.md) untuk file konfigurasi siap salin, dan baca [panduan pengguna](docs/usage.md#local-api-server) untuk kunci API serta contoh `curl` langsung.

## Berkontribusi

MacInfer bersifat sumber terbuka dan bantuan Anda sangat diterima. Berikut beberapa tempat yang bagus untuk memulai:

- Porting keluarga model baru. Setiap [issue pelacakan](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel) membagi proses porting ke dalam tahap yang bisa diselesaikan satu orang.
- Jalankan `macinfer bench` di Mac Anda dan bagikan hasilnya di [diskusi benchmark](https://github.com/macinfer/macinfer/discussions/14).
- Coba MacInfer dengan agen coding Anda, lalu laporkan apa yang berhasil dan apa yang tidak.

Baca [CONTRIBUTING.md](CONTRIBUTING.md) sebelum membuka pull request. Jika Anda memakai alat AI, baca juga [kebijakan penggunaan AI](AI_POLICY.md).

Jika MacInfer bermanfaat bagi Anda, Anda dapat mendukung pengembangannya di [GitHub Sponsors](https://github.com/sponsors/JonathanBerhe).

## Pelajari lebih lanjut

- [Halaman proyek](https://macinfer.github.io/macinfer/?lang=id) menyediakan ringkasan dan kalkulator untuk mengukur kesesuaian model di Mac Anda.
- [Panduan pengguna](docs/usage.md) menjelaskan semua perintah, server, penggunaan memori, dan cara membangun dari kode sumber.
- [Dokumen desain](docs/design.md) dan [catatan keputusan (ADR)](docs/adr/) menjelaskan cara kerja mesin ini.
- [SECURITY.md](SECURITY.md) menjelaskan cara melaporkan masalah keamanan, dan [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) berisi aturan komunitas.
- MacInfer menggunakan [Apache License 2.0](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) mencantumkan kode upstream, data uji, dan dependensi build.
