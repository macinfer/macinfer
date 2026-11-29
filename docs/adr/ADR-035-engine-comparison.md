# ADR-035: The first comparison with llama.cpp, MLX and Ollama on gpt-oss-20b

Date: 2026-11-21
Status: Accepted

## Context

The design doc gives the engine one narrow claim: the highest decode speed for a model larger than RAM on a 24 GB Mac. Its benchmark section compares the engine with llama.cpp, MLX and Ollama in three scenarios. Scenario 1 runs gpt-oss-20b in RAM, and its target is a higher decode speed than every other engine at MXFP4 weights. Scenario 2 runs the engine with a 2 GB and a 4 GB expert cache. The schedule put scenario 1 after milestone 4 and scenario 2 after milestone 6. Neither one ran, and the scripts in `bench/competitors/` never ran on any Mac.

On 2026-11-21 the owner approved the installs of llama.cpp and mlx-lm and the downloads of their gpt-oss-20b builds.

## Decision

1. `bench/competitors/compare.py` runs scenarios 1 and 2. It replaces the three untested engine scripts. `ds4.sh` stays for scenario 3.
2. Each engine gets 5 runs of each measurement, as the design doc's rules ask:
   - Decode: 256 new tokens after the 32-token prompt, as the engine reports it. MacInfer and Ollama read `p32.txt` as a chat with low reasoning effort. llama-bench and mlx_lm.benchmark use 32 random tokens.
   - Prefill: prompt tokens per second on `p1024.txt` and `p8192.txt` as raw text. llama-bench and mlx_lm.benchmark use random tokens of the same counts.
   - First token: the time from the start of the engine's process to its exit after one new token, for `p1024.txt`. For Ollama the server keeps running, and the time starts at a request with the model unloaded. "Warm" means that the weight files are in the macOS file cache. "Cold" means that `bench_file_cache --drop` removed them first.
   - Peak memory: the larger of the peak resident set and the peak memory footprint. The footprint counts GPU allocations, but a mapped file counts only in the resident set.
3. Each engine reads its own published build of gpt-oss-20b. The tables give the bytes that each build reads per decode token. They also give the decode speed as a share of that build's ceiling at the measured 287.8 GB/s (ADR-001).
4. llama.cpp runs every layer on the GPU with flash attention on, as the ggml-org guide for gpt-oss does. Its prefill takes the better of the micro-batch sizes 512 and 2048, and 2048 won. The comparison leaves out the EAGLE3 draft models of the same repository: speculative decoding changes the work per token, and the speed roadmap covers it as lever 2.
5. The engines run one at a time. The script unloads the Ollama model before the others run.

## Alternatives Considered

- Convert the official files into GGUF and MLX builds of our own. The design doc gives each engine its best documented configuration, and users run the published builds. Ollama's build already keeps the official BF16 weights.
- Report the peak memory footprint alone. llama.cpp maps its weight file, so its footprint was 0.25 GB.
- Time the first token with `llama-cli`. It is a chat program now, and `llama-completion` is the raw text tool.

## Consequences

Measured on 2026-11-21 on the M5 Pro (24 GB, 20 GPU cores) with macOS 27.2.1, on the power adapter. MacInfer at commit 25329b7 with Xcode 27.3 beta 2, llama.cpp build 12359 (b1b770d90), mlx-lm 0.32.2 with MLX 0.32.4, and Ollama 0.40.16. Medians of 5 runs. The outputs are in `bench/results/engine-comparison-apple-m5-pro-24gb-20261121/`, on the measuring Mac only: that folder is not in git.

Scenario 1, every weight in RAM:

| Engine | Build | Dense weights | GB read per decode token | Decode tokens/s | Share of its ceiling |
| --- | --- | --- | --- | --- | --- |
| MacInfer | The official files, repacked | BF16 | 3.708 | 63.9 (63.6 to 64.0) | 82% of 77.6 |
| llama.cpp | ggml-org `gpt-oss-20b-MXFP4.gguf` | Q8_0 | 2.574 | 91.4 (91.0 to 91.6) | 82% of 111.8 |
| MLX | mlx-community `gpt-oss-20b-mxfp4-bf16` | BF16 | 3.708 | 65.5 (65.3 to 65.5) | 84% of 77.6 |
| Ollama | `gpt-oss:20b`, run by a bundled llama-server | BF16 | 3.708 | 65.6 (64.4 to 66.0) | 85% of 77.6 |

| Engine | Prefill, 1,024 tokens | Prefill, 8,192 tokens | First token, warm | First token, cold | Peak memory |
| --- | --- | --- | --- | --- | --- |
| MacInfer | 1,040 tokens/s | 273 tokens/s | 2.58 s | 2.58 s | 14.6 GB |
| llama.cpp | 2,129 tokens/s | 1,903 tokens/s | 1.33 s | 2.45 s | 11.6 GB |
| MLX | 3,163 tokens/s | 3,239 tokens/s | 4.63 s | 4.44 s | 14.5 GB |
| Ollama | 1,749 tokens/s | 1,692 tokens/s | 4.21 s | 4.95 s | 14.0 GB |

Scenario 2, MacInfer with a smaller expert cache:

| Expert cache | Decode tokens/s | Prefill, 1,024 tokens | Prefill, 8,192 tokens | First token, warm | Peak memory |
| --- | --- | --- | --- | --- | --- |
| 4 GB | 26.6 (24.7 to 26.7) | 444 tokens/s | 203 tokens/s | 3.00 s | 8.4 GB |
| 2 GB | 14.5 (13.7 to 15.3) | 442 tokens/s | 202 tokens/s | 2.96 s | 6.4 GB |

- Decode at the official weights: MacInfer is 2.4% slower than MLX and Ollama. On the same weights, `bench_decode` reaches 64.7 to 66.1 tokens/s (ADR-034). So the generation loop costs about 2%, and the kernels are as fast as theirs. Lever 3 of the speed roadmap goes after this gap: fuse the small steps, about 1.6 ms per token, and encode the next token while the GPU runs.
- llama.cpp decodes 43% faster, because its build stores the attention weights, the embeddings and the output head as Q8_0 instead of BF16. A token then reads 2.57 GB instead of 3.71. Both engines reach 82% of their own ceiling. At the official weights, MacInfer's ceiling is 77.6 tokens/s, below llama.cpp's measured 91.4. So the scenario 1 target is out of reach against this build while the repack keeps every weight value. DeepSeek-V4-Flash ships its dense weights in FP8, so this question is specific to gpt-oss-20b.
- Prefill shows the largest gap: MacInfer is 1.7 to 3.0 times slower at 1,024 tokens, and 6.2 to 11.9 times slower at 8,192. The other engines keep their speed on the longer prompt, but MacInfer loses 74% of it. Its prompt passes still use the attention kernel of the decode path (ADR-032).
- First token: MacInfer is second warm and close to llama.cpp cold. Its expert store reads past the file cache (F_NOCACHE), so warm and cold take the same time. The larger part of its 2.58 s is the load of the model, before the prompt pass of about 1 s.
- Peak memory is about the same for the three engines with BF16 dense weights.
- Scenario 2: on the real prompt, decode with a small cache is slower than in `bench_decode` (32 and 16.6 tokens/s in ADR-034). A real prompt has more misses per token, as ADR-025 found. The prompt passes run at 440 tokens/s at both cache sizes.
- The first full run started right after 40 GB of downloads. There MacInfer, the first engine, decoded only 60.6 to 62.9 tokens/s. In every run since, it decoded 63.6 to 64.0. The run was repeated, and the tables use the repeat.
