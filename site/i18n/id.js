"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["id"] = {
  metaDescription:
    "Jalankan model mixture-of-experts terdepan di Mac Anda. Simpan expert panas di RAM, alirkan sisanya dari SSD NVMe, dan sajikan API Anthropic serta OpenAI secara lokal.",
  strings: {
    "nav.homeLabel": "Beranda MacInfer",
    "nav.primaryLabel": "Navigasi utama",
    "nav.mobileLabel": "Navigasi seluler",
    "nav.langLabel": "Bahasa",
    "nav.quickstart": "Mulai cepat",
    "nav.apis": "API",
    "nav.calculator": "Kalkulator",
    "nav.benchmarks": "Benchmark",
    "nav.models": "Model",
    "nav.docs": "Dokumentasi",
    "nav.github": "GitHub",
    "nav.menu": "Menu",
    "nav.close": "Tutup",
    "ui.copy": "Salin",
    "ui.copied": "Disalin",
    "hero.title": "Jalankan model MoE terdepan di Mac Anda",
    "hero.lead":
      "Simpan expert yang sering dipakai di RAM terpadu, alirkan sisanya dari SSD NVMe, dan jalankan checkpoint resmi tanpa diubah. Tanpa API cloud, tanpa kuantisasi ulang, dan cache expert yang mengembalikan RAM saat aplikasi lain membutuhkannya.",
    "hero.ctaStart": "Mulai cepat",
    "hero.ctaSize": "Ukur Mac Anda",
    "hero.proof1Val": "284B di RAM 24 GB",
    "hero.proof1Desc": "DeepSeek-V4-Flash (156 GB) pada 7,7 tok/s eksak, 10,0 tok/s dengan routing sadar-cache",
    "hero.proof2Val": "Tanpa kuantisasi ulang",
    "hero.proof2Desc": "Checkpoint resmi 4-bit dan 8-bit diverifikasi byte demi byte",
    "hero.proof3Val": "API Anthropic dan OpenAI",
    "hero.tabChat": "Obrolan terminal",
    "hero.tabServe": "Server API lokal",
    "hero.tabRepack": "Siapkan model",
    "qs.title": "Mulai cepat",
    "server.title": "API lokal untuk agen coding dan aplikasi",
    "server.colApi": "API",
    "server.colRoute": "Rute",
    "server.colUsedBy": "Dipakai oleh",
    "server.usedOpenai": "fx, aplikasi berbasis OpenAI SDK",
    "server.codeTitle": "Sajikan Qwen4-35B-A3B dan kirim satu permintaan",
    "why.title": "Mengapa MacInfer",
    "why.lead": "MacInfer menjalankan model terbuka besar di Mac Anda. Anda tidak membayar per token, dan prompt Anda tidak pernah meninggalkan komputer Anda.",
    "why.colCap": "Kemampuan",
    "why.colEngine": "MacInfer",
    "why.r1Title": "Model MoE lebih besar dari RAM",
    "why.r1Desc": "Mengalirkan expert dingin dari SSD NVMe dengan prefetch ke depan. DeepSeek-V4-Flash (156 GB) melakukan decode pada 7,7 tok/s di 24 GB.",
    "why.r2Title": "Bobot checkpoint resmi",
    "why.r2Desc": "Menjalankan MXFP4, NVFP4, MXFP8, FP8, dan BF16 apa adanya. Proses repack tidak pernah mengubah nilai.",
    "why.r3Title": "Data Anda tetap di Mac Anda",
    "why.r3Desc": "Tanpa akun dan tanpa telemetri. Server lokal hanya menerima koneksi dari Mac ini, dan hanya unduhan model yang memakai jaringan.",
    "why.r4Title": "Mac tetap lancar saat memori padat",
    "why.r4Desc": "Pemantau memori mengembalikan blok cache 512 MiB hingga 1,4 GB ke macOS",
    "why.r5Title": "Integrasi alur kerja agen",
    "why.r5Desc": "API lokal Anthropic dan OpenAI dengan penggunaan ulang prompt di RAM + SSD",
    "calc.title": "Kalkulator ukuran Mac",
    "calc.lead": "Pilih chip, ukuran RAM terpadu, dan model untuk memperkirakan cache expert otomatis dan perintah yang disarankan",
    "calc.chip": "Chip",
    "calc.ram": "RAM terpadu",
    "calc.model": "Model",
    "calc.legendFixed": "Tetap + state:",
    "calc.legendCache": "Cache expert:",
    "calc.legendOs": "macOS + margin:",
    "calc.kvExperts": "Expert di RAM",
    "calc.kvBw": "Bandwidth RAM",
    "calc.kvDisk": "Repack di SSD",
    "calc.kvCommands": "Perintah",
    "calc.verdictLow": "Bobot tetap ({fixed} GB) menyisakan sedikit RAM untuk expert pada {ram} GB",
    "calc.verdictFull": "Semua expert muat di RAM terpadu pada {ram} GB. Nol pembacaan SSD setelah pemanasan.",
    "calc.verdictGptOss16": "Gunakan --cache-gb 4 di Mac 16 GB agar RAM tersisa untuk macOS dan aplikasi lain saat expert dingin mengalir dari SSD",
    "calc.verdictStream": "Sekitar {pct}% expert tetap panas di RAM sementara expert dingin mengalir dari SSD",
    "bench.title": "Benchmark",
    "bench.tabModels": "Model",
    "bench.tabStreaming": "Streaming dan pemantau memori",
    "models.title": "Model yang didukung",
    "models.lead": "Tujuh keluarga MoE berbobot terbuka yang menjalankan checkpoint resmi untuk pembuatan teks",
    "models.colModel": "Model",
    "models.colParams": "Parameter",
    "models.colFormats": "Format",
    "models.colRepack": "Repack",
    "models.colDecode": "Decode (M5 Pro 24 GB)",
    "models.colPrefill": "Prefill",
    "models.gptDecode": "65 sampai 67 tok/s",
    "models.gptDecodeSub": "di RAM",
    "models.gptPrefill": "2.179 sampai 2.804 tok/s",
    "models.gptPrefillSub": "prompt 1K sampai 8K",
    "models.inkDecode": "24,8 sampai 25,0 tok/s",
    "models.inkDecodeSub": "cache 6 GB",
    "models.inkPrefillSub": "2,1 dtk / 1K token",
    "models.qwenDecode": "30,5 sampai 32,0 tok/s",
    "models.qwenDecodeSub": "cache 10 GB · 25,2 di 6 GB dengan bonus",
    "models.qwenPrefillSub": "4,6 dtk / 2,4K token",
    "models.dsDecodeSub": "10,0 dengan bonus cache",
    "models.dsPrefillSub": "10,4 dtk / 2K token",
    "models.gemmaDecode": "9,2 sampai 13,4 tok/s",
    "models.gemmaDecodeSub": "konteks 2,3K / coding",
    "models.gemmaPrefill": "28 sampai 31 tok/s",
    "models.gemmaPrefillSub": "3,3 sampai 5,9 dtk / giliran",
    "models.m5DecodeSub": "cache 8,3 GB · 20,5 dengan bonus cache",
    "models.m5PrefillSub": "7,3 dtk / 1K token",
    "footer.license": "MacInfer · Lisensi Apache 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "Desain",
    "footer.contributing": "Kontribusi",
    "footer.security": "Keamanan",
    "footer.notices": "Pemberitahuan"
  },
  html: {
    "hero.proof3DescHtml": "Backend lokal <code>127.0.0.1:8740</code> untuk agen coding dan SDK",
    "qs.footnoteHtml":
      'Atau jalankan <code>macinfer pull</code>, <code>macinfer chat</code>, atau <code>macinfer serve</code> tanpa argumen untuk memilih model secara interaktif. Ingin membangun dari kode sumber? Ikuti petunjuk CMake di <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.id.md" data-repo-path="blob/main/README.id.md" data-readme-link="true" target="_blank" rel="noopener">README</a>.',
    "server.leadHtml":
      "<code>macinfer serve</code> memulai server di <code>127.0.0.1:8740</code> yang hanya bisa dijangkau dari Mac ini. Server ini mendukung tiga API:",
    "bench.leadHtml":
      "Build rilis di Apple M5 Pro dengan 24 GB RAM (spesifikasi 307 GB/s, terukur 287,8 GB/s), macOS 27.2.1, dan Xcode 27.3. Batang gelap menunjukkan MacInfer saat ini. Batang abu-abu menunjukkan build lama. Skrip reproduksi tersedia di <code>bench/</code>."
  },
  quickstart: {
    step1: {
      title: "1. Pasang MacInfer",
      desc: "Pasang macinfer dan macinfer-repack dengan Homebrew"
    },
    models: {
      inkling: [
        {
          title: "2. Unduh Inkling-2-Mini (20 GB)",
          desc: "pull mengunduh checkpoint resmi dari Hugging Face, memeriksa setiap checksum, dan mengemas ulang expert ke ~/.macinfer/models"
        },
        {
          title: "3. Mulai obrolan",
          desc: "Pertahankan konteks percakapan antar giliran di terminal"
        }
      ],
      mistral5: [
        {
          title: "2. Unduh Mistral 5 Nano (63,3 GB)",
          desc: "pull mengunduh checkpoint resmi MXFP4 dan BF16 dari Hugging Face, membuang bobot visi dan MTP, lalu mengemas ulang 57,9 GB bobot teks."
        },
        {
          title: "3. Mulai obrolan",
          desc: "Menggunakan tokenisasi Tekken v15, ukuran cache otomatis, dan pemantau memori dinamis. Tambahkan --effort off untuk jawaban tanpa penalaran."
        }
      ],
      gemma4: [
        {
          title: "2. Unduh Gemma 4 26B-A4B (51,6 GB)",
          desc: "pull mengunduh checkpoint BF16 resmi dari Hugging Face, memeriksa setiap file, membuang menara visi, dan mengemas ulang 50,5 GB bobot teks."
        },
        {
          title: "3. Mulai obrolan",
          desc: "Menggunakan perhatian split-KV, ukuran cache otomatis, dan pemantau memori dinamis. Tambahkan --effort high untuk mode berpikir."
        }
      ],
      gptoss: [
        {
          title: "2. Unduh gpt-oss-20b (14 GB)",
          desc: "pull hanya mengunduh file MXFP4 dan BF16 yang dibaca MacInfer (13,8 dari 41,3 GB), memeriksa checksum, lalu mengemas ulang"
        },
        {
          title: "3. Hasilkan teks",
          desc: "Berjalan di GPU secara default. Tambahkan --cache-gb 4 di Mac 16 GB atau --cpu untuk komputasi CPU."
        }
      ],
      qwen: [
        {
          title: "2. Unduh Qwen4-35B-A3B-FP8 (60 GB)",
          desc: "pull mengunduh rilis FP8 resmi dari Hugging Face, memeriksa semua checksum, dan mengemas ulang. Hasil repack memakai 58,5 GB SSD. MacInfer menolak rilis BF16 karena tidak pernah mengkuantisasi bobot."
        },
        {
          title: "3. Mulai obrolan",
          desc: "Menggunakan ukuran cache otomatis dan pemantau memori. Gunakan --cache-bonus 0.32 untuk mengurangi bacaan SSD di cache kecil, atau --effort off untuk jawaban tanpa penalaran."
        }
      ],
      deepseek: [
        {
          title: "2. Unduh DeepSeek-V4-Flash-0731 (167 GB)",
          desc: "pull terlebih dahulu memastikan SSD cukup untuk unduhan dan repack 156 GB. Jika unduhan berhenti, jalankan ulang perintah untuk melanjutkan."
        },
        {
          title: "3. Mulai obrolan",
          desc: "Menggunakan ukuran cache otomatis, pemantau memori, dan --cache-bonus 0.32 (gunakan 0 untuk routing eksak)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "Kecepatan decode",
          sub: "Token per detik saat model menulis jawabannya",
          bars: [
            "gpt-oss-20b (semua expert di RAM)",
            "Inkling-2-Mini (cache tetap 6 GB)",
            "Inkling-2-Mini (cache 8 GB, konteks 31,2K)",
            "Qwen4-35B-A3B (cache 10 GB)",
            "Qwen4-35B-A3B (cache 6 GB, bonus cache 0,32, prompt 2,4K)",
            "Qwen4-35B-A3B (cache 6 GB, router eksak, prompt 2,4K)",
            "Mistral 5 Nano (cache 8,3 GB, router eksak)",
            "Gemma 4 26B-A4B (cache otomatis, giliran coding hangat)",
            "DeepSeek-V4-Flash (cache 8 GB, bonus cache 0,32)",
            "Gemma 4 26B-A4B (cache otomatis, konteks 2,3K, split-KV)",
            "DeepSeek-V4-Flash (cache 8 GB, router eksak)"
          ]
        },
        {
          title: "Kecepatan prompt (prefill)",
          sub: "Token per detik saat model membaca seluruh prompt",
          bars: [
            "gpt-oss-20b (semua expert di RAM, prompt 1.024 token)",
            "gpt-oss-20b (semua expert di RAM, prompt 2.048 token)",
            "gpt-oss-20b (semua expert di RAM, prompt 8.192 token)",
            "Inkling-2-Mini (cache 8 GB, prompt 1.024 token)",
            "Qwen4-35B-A3B (cache 6 GB, prompt 2.423 token)",
            "DeepSeek-V4-Flash (cache 8 GB, prompt 2.048 token)",
            "Mistral 5 Nano (cache 8,3 GB, prompt 1.016 token)"
          ]
        }
      ],
      footnote: "gpt-oss-20b muat di RAM. Model lain mengalirkan expert dari SSD ke cache."
    },
    streaming: {
      groups: [
        {
          title: "Kecepatan decode DeepSeek-V4-Flash per build",
          sub: "Token per detik pada repack resmi 156 GB, streaming dari SSD pada 24 GB RAM",
          bars: [
            "Routing sadar-cache (bonus cache 0,32, prompt coding)",
            "Router eksak (prefetch, satu pool, encode di awal)",
            "Kernel paralel (sebelum prefetch)",
            "Build streaming GPU pertama (cache 8 GB)"
          ]
        },
        {
          title: "Kecepatan decode Inkling-2-Mini saat aplikasi biasa terbuka",
          sub: "Median token per detik dari 3 putaran saat aplikasi lain menekan RAM",
          bars: [
            "Inkling-2-Mini (pemantau memori aktif)",
            "Inkling-2-Mini (pemantau memori nonaktif)"
          ]
        },
        {
          title: "Kualitas routing DeepSeek-V4-Flash",
          sub: "Jawaban benar dari 100 pertanyaan pada paket kualitas",
          bars: [
            "DeepSeek-V4-Flash (bonus cache 0,32)",
            "DeepSeek-V4-Flash (router eksak, KV cache BF16)"
          ]
        }
      ],
      footnote: "Prediktor opsional 84 MB untuk DeepSeek-V4 mengurangi bacaan SSD 17 hingga 20% dan mempercepat decode 6,8 hingga 6,9%."
    }
  }
};
