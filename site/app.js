"use strict";

// Public GitHub repository URL.
const REPO_URL = "https://github.com/macinfer/macinfer";

// Real chip bandwidth figures from src/core/chip_specs.cpp (M2 and later).
const CHIPS = {
  "m2": { name: "Apple M2", bw: 100 },
  "m2-pro": { name: "Apple M2 Pro", bw: 200 },
  "m2-max": { name: "Apple M2 Max", bw: 400 },
  "m2-ultra": { name: "Apple M2 Ultra", bw: 800 },
  "m3": { name: "Apple M3", bw: 100 },
  "m3-pro": { name: "Apple M3 Pro", bw: 150 },
  "m3-max": { name: "Apple M3 Max (40-core)", bw: 400 },
  "m3-ultra": { name: "Apple M3 Ultra", bw: 819 },
  "m4": { name: "Apple M4", bw: 120 },
  "m4-pro": { name: "Apple M4 Pro", bw: 273 },
  "m4-max": { name: "Apple M4 Max (40-core)", bw: 546 },
  "m5": { name: "Apple M5", bw: 153 },
  "m5-pro": { name: "Apple M5 Pro", bw: 307 },
  "m5-max": { name: "Apple M5 Max (40-core)", bw: 614 }
};

// Real model memory and repack figures from docs/design.md and src/model/.
const MODELS = {
  "deepseek-v4": {
    name: "DeepSeek-V4-Flash-0731",
    fixedGb: 8.85,
    stateGb: 0.6,
    expertsGb: 147.17,
    repackGb: 156.0,
    marginGb: 2.0,
    commands: "chat / serve",
    defaultCmd: "macinfer chat ~/.macinfer/models/deepseek-v4-flash-0731"
  },
  "inkling-2-mini": {
    name: "Inkling-2-Mini",
    fixedGb: 3.22,
    stateGb: 0.5,
    expertsGb: 15.70,
    repackGb: 18.9,
    marginGb: 2.0,
    commands: "chat / serve",
    defaultCmd: "macinfer chat ~/.macinfer/models/inkling-2-mini"
  },
  "qwen4-35b-a3b": {
    name: "Qwen4-35B-A3B",
    fixedGb: 4.79,
    stateGb: 0.5,
    expertsGb: 32.38,
    repackGb: 58.5,
    marginGb: 2.0,
    commands: "chat / serve",
    defaultCmd: "macinfer chat ~/.macinfer/models/qwen4-35b-a3b-fp8"
  },
  "gpt-oss-20b": {
    name: "gpt-oss-20b",
    fixedGb: 3.60,
    stateGb: 0.5,
    expertsGb: 10.18,
    repackGb: 13.8,
    marginGb: 1.0,
    commands: "generate",
    defaultCmd: 'macinfer generate ~/.macinfer/models/gpt-oss-20b "Explain hash tables."'
  }
};

const HERO_DEMOS = {
  chat: {
    cmd: "macinfer chat ~/.macinfer/models/deepseek-v4-flash-0731",
    output: [
      "device: Apple M5 Pro (24 GB unified, Metal 4, 307 GB/s)",
      "repack: 8.85 GB fixed + 147.17 GB experts (F_NOCACHE)",
      '<span class="o-ok">cache:  8.0 GB resident pool · memory watch on · cache bonus 0.32</span>',
      '<span class="o-info">decode: 10.0 tok/s (coding, bonus 0.32) · 7.7 tok/s exact (--cache-bonus 0)</span>'
    ].join("\n")
  },
  serve: {
    cmd: "macinfer serve ~/.macinfer/models/inkling-2-mini --api-key-file ~/.macinfer-key",
    output: [
      '<span class="o-strong">Serving Inkling-2-Mini on http://127.0.0.1:8740</span>',
      "routes: POST /v1/messages · GET /v1/models · /macinfer/v1/*",
      '<span class="o-ok">POST /v1/messages 200 OK · reused 11,842 prompt tokens · first token in 0.6 s</span>'
    ].join("\n")
  },
  repack: {
    cmd: "macinfer-repack models/inkling-2-mini",
    output: [
      "writing models/inkling-2-mini/macinfer/fixed.safetensors (3.22 GB)",
      "writing models/inkling-2-mini/macinfer/experts.bin       (15.70 GB)",
      '<span class="o-ok">OK: 3,072 records match source safetensors shards byte for byte (30 s)</span>'
    ].join("\n")
  }
};

const REGIMES = {
  streaming: {
    svg: `
      <svg viewBox="0 0 860 248" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, SF Pro Text, Segoe UI, sans-serif">
        <defs>
          <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1d4ed8"/>
          </marker>
          <marker id="arr-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#525252"/>
          </marker>
        </defs>

        <!-- Time axis -->
        <text x="152" y="20" font-size="13" fill="#737373">Timeline (one token decode)</text>
        <line x1="152" y1="30" x2="844" y2="30" stroke="#d4d4d4" stroke-width="1.2" marker-end="url(#arr-dark)"/>

        <!-- Lane 1: Metal 4 GPU -->
        <text x="6" y="72" font-size="15" font-weight="600" fill="#111111">Metal 4 GPU</text>
        <text x="6" y="93" font-size="13" fill="#737373">287.8 GB/s RAM</text>

        <rect x="152" y="46" width="212" height="62" rx="8" fill="#ffffff" stroke="#111111" stroke-width="1.25"/>
        <text x="168" y="72" font-size="15" font-weight="600" fill="#111111">Layer L</text>
        <text x="168" y="94" font-size="13" fill="#525252">Attention + hot experts</text>

        <line x1="364" y1="77" x2="398" y2="77" stroke="#525252" stroke-width="1.4" marker-end="url(#arr-dark)"/>

        <rect x="404" y="46" width="212" height="62" rx="8" fill="#ffffff" stroke="#111111" stroke-width="1.25"/>
        <text x="420" y="72" font-size="15" font-weight="600" fill="#111111">Layer L + 1</text>
        <text x="420" y="94" font-size="13" fill="#525252">Attention + loaded experts</text>

        <line x1="616" y1="77" x2="650" y2="77" stroke="#525252" stroke-width="1.4" marker-end="url(#arr-dark)"/>

        <rect x="656" y="46" width="190" height="62" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25" stroke-dasharray="4 3"/>
        <text x="672" y="72" font-size="15" font-weight="600" fill="#525252">Layer L + 2</text>
        <text x="672" y="94" font-size="13" fill="#737373">Encoded ahead on gate</text>

        <!-- Lane 2: NVMe SSD -->
        <text x="6" y="156" font-size="15" font-weight="600" fill="#111111">NVMe SSD</text>
        <text x="6" y="177" font-size="13" fill="#737373">F_NOCACHE</text>

        <rect x="152" y="130" width="212" height="62" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25"/>
        <text x="168" y="156" font-size="15" font-weight="600" fill="#1d4ed8">Prefetch L + 1 experts</text>
        <text x="168" y="178" font-size="13" fill="#525252">Demand first, then guesses</text>

        <rect x="404" y="130" width="212" height="62" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25"/>
        <text x="420" y="156" font-size="15" font-weight="600" fill="#1d4ed8">Prefetch L + 2 experts</text>
        <text x="420" y="178" font-size="13" fill="#525252">10.9 to 11.5 GB/s into slots</text>

        <!-- Hand-off connectors showing overlap -->
        <path d="M 364 161 L 384 161 L 384 94 L 399 94" fill="none" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arr-blue)"/>
        <path d="M 616 161 L 636 161 L 636 94 L 651 94" fill="none" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arr-blue)"/>

        <!-- Overlap callout -->
        <line x1="152" y1="210" x2="364" y2="210" stroke="#d4d4d4" stroke-width="1.2"/>
        <line x1="152" y1="204" x2="152" y2="216" stroke="#d4d4d4" stroke-width="1.2"/>
        <line x1="364" y1="204" x2="364" y2="216" stroke="#d4d4d4" stroke-width="1.2"/>
        <text x="258" y="233" text-anchor="middle" font-size="13" fill="#525252">NVMe reads overlap with GPU math</text>
      </svg>`,
    facts: [
      { k: "NVMe SSD", v: "Page-aligned records read with F_NOCACHE (10.9 to 11.5 GB/s)" },
      { k: "Unified RAM", v: "Fixed weights, KV cache, and hot expert slots pinned in Metal buffers" },
      { k: "Metal 4 GPU", v: "Register-decoded FP4/FP8 kernels and 2,048-token TensorOps prefill" }
    ],
    caption:
      "While the GPU runs layer L, priority reader threads load missing experts first and then prefetch likely experts for layer L + 1 with a lookahead router or DeepSeek-V4's optional 84 MB ridge predictor."
  },
  resident: {
    svg: `
      <svg viewBox="0 0 860 218" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, SF Pro Text, Segoe UI, sans-serif">
        <!-- Lane 1: Metal 4 GPU -->
        <text x="6" y="64" font-size="15" font-weight="600" fill="#111111">Metal 4 GPU</text>
        <text x="6" y="85" font-size="13" fill="#737373">Single buffer</text>

        <rect x="152" y="34" width="694" height="66" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25"/>
        <text x="172" y="62" font-size="15" font-weight="600" fill="#15803d">Layer 0  ·  Layer 1  ·  ...  ·  Layer N  (one unbroken command buffer)</text>
        <text x="172" y="85" font-size="13" fill="#525252">GPU builds expert tables on-device · zero CPU hand-offs · 66.8 tok/s on gpt-oss-20b (86% ceiling)</text>

        <!-- Lane 2: NVMe SSD idle -->
        <text x="6" y="152" font-size="15" font-weight="600" fill="#737373">NVMe SSD</text>
        <text x="6" y="173" font-size="13" fill="#a3a3a3">Idle</text>

        <rect x="152" y="124" width="694" height="58" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25" stroke-dasharray="5 4"/>
        <text x="499" y="158" text-anchor="middle" font-size="14" fill="#737373">0 GB read per token after warm-up · 100% of experts resident in unified RAM</text>
      </svg>`,
    facts: [
      { k: "NVMe SSD", v: "0 GB read per token after the initial warm load" },
      { k: "Unified RAM", v: "100% of fixed weights and routed experts pinned in RAM" },
      { k: "Metal 4 GPU", v: "66.8 tok/s on gpt-oss-20b in one command buffer per token" }
    ],
    caption:
      "When every expert fits in RAM for gpt-oss, the GPU builds expert tables itself and runs each decode token in one command buffer with zero CPU hand-offs and zero SSD reads."
  },
  watch: {
    svg: `
      <svg viewBox="0 0 860 184" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, SF Pro Text, Segoe UI, sans-serif">
        <defs>
          <marker id="arr-w-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#525252"/>
          </marker>
        </defs>

        <!-- Step 1 -->
        <rect x="8" y="24" width="248" height="132" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25"/>
        <text x="26" y="52" font-size="13" fill="#737373">1. Pressure signal</text>
        <text x="26" y="78" font-size="15" font-weight="600" fill="#111111">Other apps allocate RAM</text>
        <text x="26" y="106" font-size="13.5" fill="#525252">macOS starts swapping</text>
        <text x="26" y="130" font-size="13.5" fill="#525252">GPU memory waits &gt; 30%</text>

        <line x1="256" y1="90" x2="298" y2="90" stroke="#525252" stroke-width="1.5" marker-end="url(#arr-w-dark)"/>

        <!-- Step 2 -->
        <rect x="304" y="24" width="252" height="132" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25"/>
        <text x="322" y="52" font-size="13" fill="#737373">2. Memory watch acts</text>
        <text x="322" y="78" font-size="15" font-weight="600" fill="#1d4ed8">Returns one cache block</text>
        <text x="322" y="106" font-size="13.5" fill="#525252">1.4 GB (DeepSeek-V4)</text>
        <text x="322" y="130" font-size="13.5" fill="#525252">1.1 GB (Inkling-2-Mini)</text>

        <line x1="556" y1="90" x2="598" y2="90" stroke="#525252" stroke-width="1.5" marker-end="url(#arr-w-dark)"/>

        <!-- Step 3 -->
        <rect x="604" y="24" width="248" height="132" rx="8" fill="#ffffff" stroke="#d4d4d4" stroke-width="1.25"/>
        <text x="622" y="52" font-size="13" fill="#737373">3. Inkling-2-Mini, usual apps</text>
        <text x="622" y="78" font-size="15" font-weight="600" fill="#15803d">Speed holds</text>
        <text x="622" y="106" font-size="13.5" fill="#525252">22.3 tok/s with the watch</text>
        <text x="622" y="130" font-size="13.5" fill="#737373">vs 13.3 tok/s without (medians)</text>
      </svg>`,
    facts: [
      { k: "Trigger", v: "Fires when macOS swaps and GPU memory waits exceed 30%" },
      { k: "Reclaim step", v: "Releases 1.1 to 1.4 GB blocks back to macOS, down to a 2-block floor" },
      { k: "Measured", v: "Inkling-2-Mini with the usual apps open: 20.4 to 23.0 tok/s with the watch, 6.7 to 18.2 tok/s without (ADR-072)" }
    ],
    caption:
      "When GPU launch waits take over 30% of the time while macOS reads from swap, the memory watch gives expert cache blocks back to macOS one at a time, down to a two-block floor."
  }
};

const BENCHMARKS = {
  models: {
    groups: [
      {
        title: "Decode speed on Apple M5 Pro (24 GB)",
        sub: "Tokens per second, release build. Higher is faster.",
        bars: [
          { name: "gpt-oss-20b (all experts in RAM, bench_decode)", val: "66.8 tok/s", pct: 100, cls: "" },
          { name: "Qwen4-35B-A3B (10 GB cache)", val: "30.0 tok/s", pct: 44.9, cls: "is-violet" },
          { name: "Qwen4-35B-A3B after a 2,400-token prompt", val: "21.3 tok/s", pct: 31.9, cls: "is-violet" },
          { name: "Inkling-2-Mini (fixed 6 GB cache)", val: "25.0 tok/s", pct: 37.4, cls: "is-green" },
          { name: "Inkling-2-Mini at 31.2K context (BF16 KV, 8 GB cache)", val: "21.0 tok/s", pct: 31.4, cls: "is-green" },
          { name: "DeepSeek-V4-Flash (cache bonus 0.32, code)", val: "10.0 tok/s", pct: 15.0, cls: "is-blue" },
          { name: "DeepSeek-V4-Flash (exact router, up to 1M context)", val: "7.7 tok/s", pct: 11.5, cls: "is-blue" }
        ]
      },
      {
        title: "Prompt processing (prefill)",
        sub: "Chunked 2,048-token passes on Metal 4 TensorOps.",
        bars: [
          { name: "gpt-oss-20b (2,048-token prompt, in RAM)", val: "2,804 tok/s", pct: 100, cls: "" },
          { name: "gpt-oss-20b (1,024-token prompt, in RAM)", val: "2,784 tok/s", pct: 99.3, cls: "" },
          { name: "gpt-oss-20b (8,192-token prompt, in RAM)", val: "2,179 tok/s", pct: 77.7, cls: "" },
          { name: "Inkling-2-Mini (1,024 tokens, 8 GB cache)", val: "490 tok/s (2.09 s)", pct: 17.5, cls: "is-green" },
          { name: "Qwen4-35B-A3B (2,426 tokens, 6 GB cache)", val: "279 tok/s (8.7 s)", pct: 10.0, cls: "is-violet" },
          { name: "DeepSeek-V4-Flash (2,048 tokens, 8 GB cache)", val: "197 tok/s (10.4 s)", pct: 7.0, cls: "is-blue" }
        ]
      }
    ],
    footnote:
      "Test rig: Apple M5 Pro (24 GB RAM, 307 GB/s spec, 287.8 GB/s measured) · macOS 27.2.1 · Xcode 27.3."
  },
  streaming: {
    groups: [
      {
        title: "Larger-than-RAM streaming: DeepSeek-V4-Flash (156 GB on 24 GB RAM)",
        sub: "Measured on the official 156 GB repack streamed from NVMe SSD.",
        bars: [
          { name: "Cache-aware routing (bonus 0.32, coding)", val: "9.99 tok/s", pct: 100, cls: "is-green" },
          { name: "Exact router + prefetch + one pool + encode-ahead", val: "7.75 tok/s", pct: 77.6, cls: "is-blue" },
          { name: "Parallel kernels before prefetch", val: "5.76 tok/s", pct: 57.7, cls: "" },
          { name: "First GPU streaming build (8 GB cache)", val: "4.61 tok/s", pct: 46.1, cls: "is-grey" }
        ]
      },
      {
        title: "Busy-Mac resilience and routing quality",
        sub: "Active-app memory pressure runs and the 100-question quality suite.",
        bars: [
          { name: "DeepSeek-V4 quality score (cache bonus 0.32)", val: "99 / 100", pct: 99, cls: "is-green" },
          { name: "DeepSeek-V4 quality score (exact BF16 KV)", val: "99 / 100", pct: 99, cls: "" },
          { name: "Inkling-2-Mini with usual apps, watch on (median of 3 rounds)", val: "22.3 tok/s", pct: 89.4, cls: "is-blue" },
          { name: "Inkling-2-Mini with usual apps, watch off (median of 3 rounds)", val: "13.3 tok/s", pct: 53.0, cls: "is-grey" }
        ]
      }
    ],
    footnote:
      "An optional 84 MB DeepSeek-V4 guess predictor cuts SSD reads by 17 to 20% and speeds decode by 6.8 to 6.9%."
  },
  engines: {
    groups: [
      {
        title: "When models fit in RAM: gpt-oss-20b decode",
        sub: "Same harness, medians of 5 runs (ADR-035, 2026-11-21). On the official BF16 dense weights, MacInfer is 2.4% slower than Ollama and MLX. The llama.cpp build stores dense weights as Q8_0 and reads 31% fewer bytes per token.",
        bars: [
          { name: "MacInfer (official BF16 dense weights)", val: "63.9 tok/s", pct: 69.9, cls: "is-blue" },
          { name: "Ollama (official BF16 dense weights)", val: "65.6 tok/s", pct: 71.8, cls: "is-grey" },
          { name: "MLX (official BF16 dense weights)", val: "65.5 tok/s", pct: 71.7, cls: "is-grey" },
          { name: "llama.cpp (Q8_0 dense weights, smaller build)", val: "91.4 tok/s", pct: 100, cls: "is-grey" }
        ]
      },
      {
        title: "gpt-oss-20b Metal 4 TensorOps prefill",
        sub: "32x128 MXFP4 tiles plus per-SIMD-group tiled attention on 2,048-token passes.",
        bars: [
          { name: "MacInfer (1,024 tokens, 2,048-token passes)", val: "2,784 tok/s", pct: 100, cls: "is-blue" },
          { name: "MacInfer (8,192 tokens, 2,048-token passes)", val: "2,179 tok/s", pct: 78.3, cls: "is-blue" },
          { name: "MacInfer (8,192 tokens, 512-token passes)", val: "1,896 tok/s", pct: 68.1, cls: "" },
          { name: "MacInfer baseline before tiled attention (8,192)", val: "273 tok/s", pct: 9.8, cls: "is-grey" }
        ]
      }
    ],
    footnote:
      "Measured with bench/competitors/compare.py on the same 24 GB M5 Pro test rig."
  }
};

const QUICKSTART = {
  inkling: [
    {
      title: "1. Install MacInfer",
      desc: "Install macinfer and macinfer-repack with Homebrew.",
      cmd: "brew install macinfer/tap/macinfer"
    },
    {
      title: "2. Download Inkling-2-Mini (20 GB)",
      desc: "Pull downloads the official checkpoint from Hugging Face, compares every checksum, and repacks the routed experts into ~/.macinfer/models.",
      cmd: "macinfer pull inkling-2-mini"
    },
    {
      title: "3. Start a chat",
      desc: "Keep conversation state across turns in the terminal.",
      cmd: "macinfer chat ~/.macinfer/models/inkling-2-mini"
    }
  ],
  gptoss: [
    {
      title: "1. Install MacInfer",
      desc: "Install macinfer and macinfer-repack with Homebrew.",
      cmd: "brew install macinfer/tap/macinfer"
    },
    {
      title: "2. Download gpt-oss-20b (14 GB)",
      desc: "Pull downloads only the MXFP4 and BF16 files that MacInfer reads (13.8 of 41.3 GB), compares their checksums, and repacks them.",
      cmd: "macinfer pull gpt-oss-20b"
    },
    {
      title: "3. Generate text",
      desc: "Runs on the GPU by default. Add --cache-gb 4 on 16 GB Macs or --cpu for CPU math.",
      cmd: 'macinfer generate ~/.macinfer/models/gpt-oss-20b "Explain hash tables in three sentences."'
    }
  ],
  qwen: [
    {
      title: "1. Install MacInfer",
      desc: "Install macinfer and macinfer-repack with Homebrew.",
      cmd: "brew install macinfer/tap/macinfer"
    },
    {
      title: "2. Download Qwen4-35B-A3B-FP8 (60 GB)",
      desc: "Pull downloads the official FP8 release from Hugging Face, compares every checksum, and repacks it. The repack takes 58.5 GB of SSD space. MacInfer refuses the BF16 release, because it never quantizes weights.",
      cmd: "macinfer pull qwen4-35b-a3b-fp8"
    },
    {
      title: "3. Start a chat",
      desc: "Uses automatic cache sizing and the memory watch. Pass --effort off for answers without reasoning.",
      cmd: "macinfer chat ~/.macinfer/models/qwen4-35b-a3b-fp8"
    }
  ],
  deepseek: [
    {
      title: "1. Install MacInfer",
      desc: "Install macinfer and macinfer-repack with Homebrew.",
      cmd: "brew install macinfer/tap/macinfer"
    },
    {
      title: "2. Download DeepSeek-V4-Flash-0731 (167 GB)",
      desc: "Pull first makes sure that the SSD has space for the download and the 156 GB repack. If the download stops, run the command again. It continues where it stopped.",
      cmd: "macinfer pull deepseek-v4-flash-0731"
    },
    {
      title: "3. Start a chat",
      desc: "Uses automatic cache sizing, memory watch, and --cache-bonus 0.32 (pass 0 for exact routing).",
      cmd: "macinfer chat ~/.macinfer/models/deepseek-v4-flash-0731"
    }
  ]
};

function copyText(text, button) {
  if (!navigator.clipboard) {
    return;
  }
  navigator.clipboard.writeText(text).then(() => {
    const prev = button.textContent;
    button.textContent = "Copied";
    setTimeout(() => {
      button.textContent = prev;
    }, 1400);
  });
}

function wireRepoLinks() {
  const base = REPO_URL.replace(/\/+$/, "");
  document.querySelectorAll("a[data-repo-path]").forEach((link) => {
    const rel = link.dataset.repoPath;
    link.href = rel ? `${base}/${rel}` : base;
  });
}

let currentDemo = "chat";
function renderHeroDemo(key) {
  currentDemo = key;
  const demo = HERO_DEMOS[key];
  document.getElementById("hero-cmd").textContent = demo.cmd;
  document.getElementById("hero-output").innerHTML = demo.output;
  document.querySelectorAll(".cmd-tab").forEach((btn) => {
    const active = btn.dataset.demo === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
}

function renderRegime(key) {
  const r = REGIMES[key];
  document.getElementById("arch-svg").innerHTML = r.svg;
  document.getElementById("arch-facts").innerHTML = r.facts
    .map(
      (f) => `
      <div class="arch-fact">
        <span class="arch-fact-k">${f.k}</span>
        <span class="arch-fact-v">${f.v}</span>
      </div>`
    )
    .join("");
  document.getElementById("arch-caption").textContent = r.caption;

  document.querySelectorAll("[data-regime]").forEach((btn) => {
    const active = btn.dataset.regime === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
}

const calcState = { chip: "m5-pro", ram: 24, model: "deepseek-v4" };

function updateCalculator() {
  const chip = CHIPS[calcState.chip];
  const model = MODELS[calcState.model];
  const ram = calcState.ram;

  const workingSet = ram <= 16 ? ram * 0.79 : ram * 0.75;
  const fixedAndState = model.fixedGb + model.stateGb;
  const rawCache = Math.max(0, workingSet - fixedAndState - model.marginGb);
  const effectiveCache = Math.min(rawCache, model.expertsGb);
  const pctCached = Math.min(100, (effectiveCache / model.expertsGb) * 100);
  const osHeadroom = Math.max(0, ram - fixedAndState - effectiveCache);

  const headline = document.getElementById("calc-headline");
  const cacheSeg = document.getElementById("seg-cache");
  const cacheSwatch = document.getElementById("sw-cache");
  let cmd = model.defaultCmd;
  let isFull = false;

  if (rawCache < 1.5) {
    headline.className = "verdict-text status-neutral";
    headline.textContent = `Fixed weights (${model.fixedGb.toFixed(1)} GB) leave little RAM for experts on ${ram} GB.`;
    cmd = `${model.defaultCmd} --cache-gb 2`;
  } else if (pctCached >= 99.5) {
    headline.className = "verdict-text status-green";
    headline.textContent = `Every expert fits in unified RAM on ${ram} GB. Zero SSD reads after warm-up.`;
    isFull = true;
  } else if (calcState.model === "gpt-oss-20b" && ram <= 16) {
    headline.className = "verdict-text status-blue";
    headline.textContent = "Pass --cache-gb 4 on 16 GB Macs to leave RAM for macOS and other apps while cold experts stream from SSD.";
    cmd = `${model.defaultCmd} --cache-gb 4`;
  } else {
    headline.className = "verdict-text status-blue";
    headline.textContent = `About ${pctCached.toFixed(pctCached < 10 ? 1 : 0)}% of experts stay hot in RAM while cold experts stream from SSD.`;
  }

  cacheSeg.classList.toggle("is-full", isFull);
  cacheSwatch.classList.toggle("is-full", isFull);

  document.getElementById("val-fixed").textContent = `${fixedAndState.toFixed(1)} GB`;
  document.getElementById("val-cache").textContent = `${effectiveCache.toFixed(1)} GB`;
  document.getElementById("val-os").textContent = `${osHeadroom.toFixed(1)} GB`;
  document.getElementById("val-pct").textContent = `${pctCached.toFixed(pctCached < 10 ? 1 : 0)}%`;
  document.getElementById("val-bw").textContent = `${chip.bw} GB/s`;
  document.getElementById("val-disk").textContent = `${model.repackGb.toFixed(1)} GB`;
  document.getElementById("val-mode").textContent = model.commands;
  document.getElementById("calc-cmd").textContent = cmd;

  const fixedPct = Math.min(100, (fixedAndState / ram) * 100);
  const cachePct = Math.min(100 - fixedPct, (effectiveCache / ram) * 100);
  const osPct = Math.max(0, 100 - fixedPct - cachePct);

  document.getElementById("seg-fixed").style.width = `${fixedPct.toFixed(1)}%`;
  cacheSeg.style.width = `${cachePct.toFixed(1)}%`;
  document.getElementById("seg-os").style.width = `${osPct.toFixed(1)}%`;
}

function renderBenchmarks(key) {
  const data = BENCHMARKS[key];
  const container = document.getElementById("bench-content");
  const groupsHtml = data.groups
    .map((group) => {
      const bars = group.bars
        .map(
          (bar) => `
          <div class="bar-row">
            <div class="bar-top">
              <span>${bar.name}</span>
              <span class="bar-val">${bar.val}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${bar.cls}" style="width: ${bar.pct}%"></div>
            </div>
          </div>`
        )
        .join("");
      return `
        <div>
          <h3>${group.title}</h3>
          <p class="bench-sub">${group.sub}</p>
          <div class="bar-list">${bars}</div>
        </div>`;
    })
    .join("");

  container.innerHTML = `
    <div class="bench-groups">${groupsHtml}</div>
    <div class="bench-foot">${data.footnote}</div>`;

  document.querySelectorAll("[data-bench]").forEach((btn) => {
    const active = btn.dataset.bench === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
}

function renderQuickStart(key) {
  const steps = QUICKSTART[key];
  const container = document.getElementById("qs-steps");
  container.innerHTML = steps
    .map(
      (step, idx) => `
      <li class="step-item">
        <div class="step-head">
          <span class="step-title">${step.title}</span>
          <button type="button" class="copy-btn" data-qs-copy="${idx}">Copy</button>
        </div>
        <p>${step.desc}</p>
        <pre><code>${step.cmd}</code></pre>
      </li>`
    )
    .join("");

  container.querySelectorAll("[data-qs-copy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      copyText(steps[Number(btn.dataset.qsCopy)].cmd, btn);
    });
  });

  document.querySelectorAll("[data-qs]").forEach((btn) => {
    const active = btn.dataset.qs === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
}

function init() {
  wireRepoLinks();
  renderHeroDemo("chat");
  renderRegime("streaming");
  updateCalculator();
  renderBenchmarks("models");
  renderQuickStart("inkling");

  const menuBtn = document.getElementById("menu-toggle");
  const mobileNav = document.getElementById("mobile-nav");
  menuBtn.addEventListener("click", () => {
    const open = mobileNav.hidden;
    mobileNav.hidden = !open;
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.textContent = open ? "Close" : "Menu";
  });
  mobileNav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      mobileNav.hidden = true;
      menuBtn.setAttribute("aria-expanded", "false");
      menuBtn.textContent = "Menu";
    });
  });

  document.querySelectorAll(".cmd-tab").forEach((btn) => {
    btn.addEventListener("click", () => renderHeroDemo(btn.dataset.demo));
  });
  document.getElementById("copy-hero-cmd").addEventListener("click", (event) => {
    copyText(HERO_DEMOS[currentDemo].cmd, event.currentTarget);
  });

  document.querySelectorAll("[data-regime]").forEach((btn) => {
    btn.addEventListener("click", () => renderRegime(btn.dataset.regime));
  });

  document.getElementById("calc-chip").addEventListener("change", (event) => {
    calcState.chip = event.target.value;
    updateCalculator();
  });

  document.querySelectorAll("#ram-pills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      calcState.ram = Number(pill.dataset.ram);
      document.querySelectorAll("#ram-pills .pill").forEach((p) => {
        p.classList.toggle("active", p === pill);
      });
      updateCalculator();
    });
  });

  document.querySelectorAll("#model-pills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      calcState.model = pill.dataset.model;
      document.querySelectorAll("#model-pills .pill").forEach((p) => {
        const active = p === pill;
        p.classList.toggle("active", active);
        p.setAttribute("aria-checked", String(active));
      });
      updateCalculator();
    });
  });

  document.getElementById("copy-calc-cmd").addEventListener("click", (event) => {
    copyText(document.getElementById("calc-cmd").textContent, event.currentTarget);
  });

  document.querySelectorAll("[data-bench]").forEach((btn) => {
    btn.addEventListener("click", () => renderBenchmarks(btn.dataset.bench));
  });

  document.querySelectorAll("[data-qs]").forEach((btn) => {
    btn.addEventListener("click", () => renderQuickStart(btn.dataset.qs));
  });

  document.getElementById("copy-server-cmd").addEventListener("click", (event) => {
    copyText(document.getElementById("server-snippet").textContent, event.currentTarget);
  });
}

document.addEventListener("DOMContentLoaded", init);
