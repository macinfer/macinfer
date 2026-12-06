# Benchmarks

Build the benchmarks with the release preset. A debug build has sanitizers and no optimization, so its speeds mean nothing.

```bash
cmake --preset release
```

```bash
cmake --build --preset release
```

| Program or folder | What it measures | Needs |
| --- | --- | --- |
| `macinfer bench <model_dir>` | The same run on every Mac: `prompts/p1024.txt` as raw text, then 256 greedy tokens with no stop token. It prints the prompt and decode speeds and one summary line to post, or JSON with `--json` (ADR-086). It works from a Homebrew install | A repacked model |
| `day_one.sh` | Every measurement that works without the kernels, on a new Mac. See "Day one" below | The release build and the gpt-oss-20b repack |
| `bench_ssd_read` | SSD bandwidth through the engine's own reader, with expert-size reads. `--cold` drops the file from the macOS cache first | Any large file |
| `bench_file_cache` | How much of each file the macOS cache holds. `--drop` drops it, with no root | Any file |
| `bench_cache_hit_rate` | Replays routing traces, or synthetic Zipf routing, through the cache policy and the prefetch rules: misses, reads and GB per token. See "Routing traces" below | A trace from `generate --trace`, or nothing |
| `bench_cache_policy` | CPU time of the cache policy per token, called as the expert store calls it, for the gpt-oss-20b and DeepSeek-V4-Flash shapes. Its checksum shows whether two builds make the same choices (ADR-050) | Nothing |
| `bench_tokenizer` | Tokenizer encode speed on one thread, with a checksum of the token IDs | `tokenizer.json` |
| `bench_cpu_ops` | Speed of the CPU matrix products at the gpt-oss-20b shapes, for one token and for a prefill chunk. See "CPU math" below | Nothing |
| `macinfer generate --cpu --profile <file>`, then `macinfer profile-report <file>` | Speed of the CPU runner and the time of each term per token | The repacked weights |
| `bench_calibrate_ram` | The real read speed of the GPU from RAM, with the calibration kernel. See "RAM calibration" below | `engine.metallib`, so the Metal compiler |
| `bench_decode` | Decode speed of the GPU runner and where each token's time goes. With a small cache also the misses, the SSD bytes, the expert wait and the prefetch counters | The repacked weights and `engine.metallib` |
| `bench_qwen4_decode` | Decode speed of the Qwen 4 GPU runner after a prompt of `docs/design.md`, and where each token's time goes: GPU busy and idle time, the CPU's waits, expert misses. `--parts` times the parts of each layer. Its checksum shows whether two builds decode the same | The Qwen 4 repack, `tests/data/qwen4-35b-a3b-fp8/layers.safetensors` and `engine.metallib` |
| `bench_matvec` | Read speed of the decode matrix-vector kernels at the gpt-oss-20b shapes and at the DeepSeek-V4-Flash shapes, with the count of each product per token. `--model gpt-oss` or `--model v4` runs the shapes of one model | `engine.metallib` |
| `bench_matmul` | Speed of the prefill matmuls on TensorOps at the gpt-oss-20b shapes: MXFP4, half weights, and the dequantize-to-fp16 baseline | `engine.metallib` |
| `bench_prefill` | Prompt speed of the GPU runner on a 2,048-token prompt: MXFP4 prompt passes, the dequantize-to-fp16 baseline, and token by token. It measures the exit of milestone 7 | The repacked weights and `engine.metallib` |
| `bench_v4_decode` | Decode speed of DeepSeek-V4-Flash on the GPU with streamed experts, next to the performance model: the misses, the SSD bytes and the expert wait per token (ADR-047). It splits each token into GPU busy time, GPU idle time between the command buffers, and expert waits. With `--kernel-times`, it also prints the GPU time of each kernel per token (ADR-048). Prefetch is on by default: `--no-prefetch` turns it off, and `--prefetch-guesses` sets the guesses per scored layer. It prints the recall of the guesses (ADR-049). `--no-guess-predictor` ignores the repack's `predictor.safetensors`, and `--plain-guesses` ranks the guesses without the cache bonus (ADR-064). It splits the rest of the idle time into CPU wake-ups, GPU launches and encoding. `--no-encode-ahead` and `--gpu-may-sleep` turn off the encoding ahead and the empty kernels that keep the GPU awake during the expert waits (ADR-051). The expert cache keeps all layers in one pool, and `--layer-quotas` gives each layer its quota instead (ADR-052). The prompt, at most 2,310 tokens of `tests/data/deepseek-v4-flash/layers.safetensors`, goes through `GpuRunner::prompt()`: in passes of up to `--prompt-pass` tokens, or token by token with `--prompt-pass 1`. It prints the prompt's time and SSD bytes. For passes it also prints where their time went and the largest loan of cache slots for their buffers (ADR-054). `--tokens 0` stops after the prompt (ADR-053). It prints the start's time, which ends with a warm-up. It prints a timeline of every 32 tokens with the launch waits and swap reads. It also prints each block of the cache that went back to macOS. `--no-warm-up`, `--fixed-cache` and `--cache-block-gb` give the behavior before ADR-056. `--chat <text>` decodes a real answer in the chat format. `--cache-bonus` times cache-aware routing, and `--compare-bonus` measures how much a bonus changes the next-token probabilities (ADR-057). `--reader-threads` and `--read-chunk-mb` set the SSD reader | The repack in `models/deepseek-v4-flash-0731/macinfer` and `engine.metallib` |
| `bench_memory_load` | An app that keeps memory in use, to test the engine on a busy Mac (ADR-056). It fills `<GB>` with random bytes that do not compress and touches each page every `--period` seconds. `--gpu` makes the memory resident Metal buffers instead. It prints the swap traffic and the wired memory of the whole Mac | Nothing |
| `bench_v4_dspark` | How often the DSpark drafter of DeepSeek-V4-Flash guesses the main model's next tokens (ADR-063). `record` decodes the prompts of `prompts/dspark.jsonl` on the GPU, greedily in chat mode, and keeps the drafter's input at each position. With `--ffn-inputs` it also keeps each layer's router input, the training data of `tools/guess_predictor.py` (ADR-064). `draft` replays the drafter on the CPU and compares its drafts with the decoded tokens. `uv run tools/dspark.py` prints the acceptance per draft, per kind of prompt, with the confidence head and at temperature 1 | The repack in `models/deepseek-v4-flash-0731/macinfer` and `engine.metallib` for `record`, the checkpoint's own files for `draft` |
| `bench_v4_quality` | The replies of DeepSeek-V4-Flash to the quality test in `prompts/quality.jsonl`: 100 questions with right answers, in five kinds. It opens the model once and gives each question a new conversation, decodes greedily and writes one JSON line per question. `--cache-bonus` sets cache-aware routing (ADR-057). `uv run tools/quality.py grade` grades one run or compares two (ADR-059) | The repack in `models/deepseek-v4-flash-0731/macinfer` and `engine.metallib` |
| `prompts/` | The fixed prompts: `p32.txt`, `p1024.txt` and `p8192.txt`. See "Prompts" below | |
| `competitors/compare.py` | Scenarios 1 and 2 of the comparison with llama.cpp, MLX and Ollama: decode, prefill, first token and peak memory, 5 runs each (ADR-035). Run it with `uv run`. See "Engine comparison" below | The release build, the other engines and their model files |
| `competitors/` | `ds4.sh` holds the scenario 3 command for ds4, which has not run yet. `tokenizer_speed.py` times tiktoken and Hugging Face tokenizers | The other engine |
| `results/` | Result files. The runs that earlier sessions committed stay in git, and new runs stay local. `results/README.md` lists them | |

The design doc has the scenarios, the metrics and the rules. See the section "Benchmark against other engines".

## Day one

On a new Mac, run this from the repository root, on the power adapter, with other apps closed:

```bash
bench/day_one.sh
```

It builds the release preset, records the machine, runs the release tests, and measures what works without the Metal kernels:

- cold SSD reads of the expert file, at 1, 4, 8 and 16 reads in flight
- `bench_cpu_ops`
- `macinfer info` and `plan`, with the RAM bandwidth of the chip
- `generate --cpu` on `p32.txt` and `p1024.txt`, each with a cold expert file, a profile and a routing trace. The cache is 4 GB, and on a Mac with 24 GB or more also the automatic size
- replays of the `p32.txt` trace from a 2 GB cache to all experts, and with 0 to 5 guesses

The results go to `bench/results/day-one-<chip>-<RAM>-<date>/`, and `summary.md` holds the main numbers. The script also checks that the greedy answer of `p32.txt` is the same, byte for byte, as on the M1 Pro (ADR-015). It passes `--date 2026-11-16`, the date of the stored answer, because the prompt holds the date (ADR-018). Without the weights, it prints the commands to download and repack them, and stops. `--quick` checks the script itself in about a minute and a half: no tests, `p32.txt` only, 4 GB only.

## First measurements

Measured on 2026-11-15 on the M1 Pro (16 GB, 512 GB SSD, macOS 27.2.1), release build.

`bench_ssd_read` on a 5.3 GB file that had not been read before, 13,254,656-byte reads (one gpt-oss-20b expert record) at random offsets:

| Reads in flight | Reader threads | GB/s | Time per expert |
| --- | --- | --- | --- |
| 1 | 1 | 3.82 | 3.47 ms |
| 4 | 4 | 4.22 | 3.14 ms |
| 8 | 8 | 4.38 | 3.02 ms |

Measured again on 2026-11-16 on `experts.bin` itself (10.2 GB), right after dropping it from the macOS file cache: `msync(MS_INVALIDATE)` on a mapping of the file, then `mincore` showed 0% cached. These are the numbers to use (ADR-012):

| Reads in flight | Reader threads | GB/s | Time per expert |
| --- | --- | --- | --- |
| 1 | 1 | 4.12 | 3.21 ms |
| 4 | 4 | 6.10 | 2.17 ms |
| 8 | 8 | 6.05 | 2.19 ms |

`bench_cache_hit_rate` with synthetic Zipf routing, 3,000 tokens with 500 of warmup, before ADR-012. Synthetic routing is not real routing: these numbers only show the shape of the curve. "Routing traces" below has real routing.

| Model shape | Cache | Routing | Miss rate | Estimated tokens/s |
| --- | --- | --- | --- | --- |
| gpt-oss-20b, SSD 4.3 GB/s | 2 GB, 151 slots | Zipf 1.0 | 51% | 6.2 |
| gpt-oss-20b, SSD 4.3 GB/s | 4 GB, 302 slots | Zipf 1.0 | 28% | 10.7 |
| V4-Flash, SSD 6.5 GB/s | 9 GB, 663 slots | Zipf 1.0 | 54% | 3.2 |
| V4-Flash, SSD 6.5 GB/s | 9 GB, 663 slots | Zipf 0.6 | 78% | 2.3 |
| V4-Flash, SSD 6.5 GB/s | 9 GB, 663 slots | Uniform | 94% | 1.9 |

## CPU runner

`macinfer generate --cpu` on the M1 Pro with the real gpt-oss-20b weights, measured on 2026-11-15. The runs use greedy sampling, low reasoning effort and a 4 GB expert cache (39% of the experts). The KV cache holds 8,192 tokens, the prompt is `p32.txt`, and each run makes 256 new tokens. The time per token comes from `macinfer profile-report`, and the counters from the last line of `generate`.

| Prefetch | Prefill tokens/s | Decode tokens/s | Compute ms/token | Expert wait ms/token | Read from the SSD |
| --- | --- | --- | --- | --- | --- |
| None (`--no-prefetch`) | 6.6 | 6.5 | 83 | 70 | 120 GB |
| 8 guesses, one read queue (before ADR-006) | 6.1 | 4.7 to 5.1 | 86 | 110 to 128 | 418 GB |
| 4 guesses, demand reads first (ADR-006) | 8.4 | 7.6 to 8.1 | 79 | 44 | 169 GB |
| The same with the new MXFP4 kernel (ADR-007) | 8.5 and 9.1 | 7.7 and 7.8 | 72 and 74 | 55 and 56 | 168 GB |
| The same with cancelled wrong guesses (ADR-008, now) | 7.4 to 9.2 | 7.8 to 8.3 | 68 to 74 | 52 to 55 | 165 GB |
| The same with 3 guesses (`--prefetch-guesses 3`) | 8.8 and 9.4 | 8.1 and 8.1 | 66 | 55 and 56 | 143 GB |
| 4 guesses, the same code, cold file cache (2026-11-16) | 9.7 and 9.8 | 9.0 and 8.9 | 56 and 57 | 54 and 53 | 163 GB |
| The same with the new cache policy (ADR-012) | 9.9 and 9.9 | 10.2 and 10.5 | 55 and 54 | 42 and 40 | 125 GB |
| The same code, measured again before ADR-013 | 10.3 and 10.4 | 10.7 and 10.6 | 54 and 56 | 38 and 37 | 125 GB |
| Ready experts first (ADR-013, now) | 10.6 and 11.0 | 11.0 and 11.4 | 58 and 57 | 32 and 30 | 124 GB |

The new MXFP4 kernel makes the compute faster, but not the decode, because the expert wait is now the larger cost. A run reads 168 GB, about 0.48 GB per token. Cold, this SSD reads 6.1 GB/s, so the reads take about 78 ms of the 110 to 130 ms per token. The rest of the wait comes from reads that cannot start until the router of their layer has run. ADR-006 has the full prefetch comparison, ADR-007 the MXFP4 kernel, and ADR-008 the cancelled guesses.

### Prefill in chunks

Since ADR-016, the CPU runner reads a prompt in passes of up to 512 tokens (`--prefill-chunk`). Each pass reads every weight and every expert once for all its tokens. The logits are the same as with one token per pass, bit for bit. Measured on 2026-11-16 with `p1024.txt` (1,091 prompt tokens with the chat template), a 4 GB expert cache, a cold expert file and 16 new tokens:

| Tokens per pass | 1 (before) | 16 | 32 | 64 | 128 | 256 | 512 (now) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prefill tokens/s | 10.6 to 10.9 | 29.0 | 35.6 | 44.6 | 35.8 to 45.7 | 45.2 | 42.6 to 47.6 |
| Read from the SSD | 338 GB | 150 GB | 117 GB | 90 GB | 74 GB | 48 GB | 32 GB |

From 64 tokens per pass on, the CPU math is the limit, at about 15 ms per token. ADR-016 has the runs of both binaries and the decode check.

## Routing traces

`macinfer generate --trace <file>` writes one line per token: the experts that each layer picked, and the guesses one and two layers ahead (ADR-012). Both runners write it, and `bench_decode --trace <file>` too (ADR-025). Streaming changes no logit, so a trace is the same for every cache size. The GPU runner with every expert in RAM records it fastest. `bench_cache_hit_rate` replays one or more traces through the real cache policy and the expert store's prefetch rules, in milliseconds. The traces of ADR-012 came from these commands on the M1 Pro, with the outputs in `bench/results/traces/`:

```bash
build/release/src/cli/macinfer generate models/gpt-oss-20b --prompt-file bench/prompts/p32.txt --cpu --cache-gb 4 --temperature 0 --effort low --max-tokens 256 --trace bench/results/traces/p32.jsonl
```

The same for `p1024.txt` (256 new tokens), and for two prompts of 384 new tokens: a C++ LRU cache, and a short story in Italian. Then replay them, here with the engine's settings for a 4 GB cache:

```bash
build/release/bench/bench_cache_hit_rate --trace bench/results/traces/p32.jsonl,bench/results/traces/p1024.jsonl --slots 301 --guesses 4
```

Add `--cancel` for the other bound of the reads, and `--halving`, `--rebalance`, `--depth` or `--min-prob` to try other settings. The comment at the top of `bench/cache_hit_rate.cpp` lists every option. ADR-012 has the check against real runs and the sweeps.

To compare a run of the GPU runner with the replay, record the trace of that run. Then replay it with the run's slot count and guesses. `bench_decode` prints the slot count, and its counters leave out the first token, so the replay needs `--warmup 1`. Without prefetch the replay gives the run's counters exactly. With prefetch the run's SSD bytes lie between the replay without `--cancel` and the replay with it (ADR-026):

```bash
build/release/bench/bench_decode models/gpt-oss-20b --cache-gb 4 --trace /tmp/run.jsonl
build/release/bench/bench_cache_hit_rate --trace /tmp/run.jsonl --slots 301 --guesses 4 --warmup 1
```

Two options replay simpler policies as baselines (ADR-050). `--eviction lru` evicts the expert whose last use is the oldest, and `--shared-pool` puts all layers in one pool with no quotas. Together they are the expert cache of FreeToken:

```bash
build/release/bench/bench_cache_hit_rate --trace bench/results/traces/p32.jsonl,bench/results/traces/p1024.jsonl --slots 150 --eviction lru --shared-pool
```

A replay places the guesses for the next layer before a layer takes its experts, as the CPU runner does. `--acquire-first` replays the order of the GPU runners: the layer takes its experts first, then its guesses start. With quotas the two orders give almost the same counts. In one pool they differ, because a guess can evict an expert of any layer.

## CPU math

`bench_cpu_ops` times the CPU matrix-vector products at the gpt-oss-20b shapes, best of `--repeats` runs (default 5). It needs no weights: it fills 96 experts (1.27 GB) and 24 layers of attention and router weights (1.28 GB) with random bytes.

```bash
build/release/bench/bench_cpu_ops
```

Measured on 2026-11-15 on the M1 Pro. "From RAM" is one token's expert math: 24 layers of 4 experts, each a gate_up and a down product. "Hot" repeats one layer's 4 experts, so most of the weights stay in the caches.

| Version | Experts from RAM | Experts hot | lm_head BF16 |
| --- | --- | --- | --- |
| Old MXFP4 kernel, one call per expert (before ADR-007) | 55.3 and 61.5 ms (21 to 23 GB/s) | 2.10 and 2.42 ms | 10.3 ms (112 GB/s) |
| New kernel, one call per expert | 33.7 to 40.1 ms (32 to 38 GB/s) | 1.22 to 1.37 ms | 9.8 to 11.4 ms |
| New kernel, one call per layer (now) | 23.7 to 27.8 ms (46 to 54 GB/s) | 0.90 to 1.27 ms | 10.2 and 10.6 ms |

"Attention" is one token's other BF16 products: per layer q, k, v and o, the router and the guess for the next layer. Grouped runs q, k and v in one loop, and the router and the guess in another (ADR-009).

| Version | Attention from RAM | Attention hot |
| --- | --- | --- |
| One call per product (before ADR-009) | 15.8 to 16.3 ms (79 to 81 GB/s) | 0.62 to 0.64 ms |
| Grouped (now) | 13.5 to 14.3 ms (90 to 95 GB/s) | 0.54 and 0.55 ms |

The last rows time one layer of a prefill chunk of 512 tokens (ADR-016): its 32 experts, each for 64 tokens, and its BF16 products. `--chunk` sets another size. On 2026-11-16 the experts took 0.47 ms per token, at 212 GMAC/s (billions of multiply-adds per second). The BF16 products took 0.15 ms per token, at 176 GMAC/s. The one-token kernels reach about 100 GMAC/s.

Other programs on the Mac move these numbers by about 10%, so run the benchmark at least twice.

## RAM calibration

`bench_calibrate_ram` runs the `calibrate_read` kernel. The kernel reads a buffer once and adds up its 32-bit words, and the program compares the sum with the CPU's sum after every run. The kernel's GB/s is the highest rate at which a kernel can read weights on this Mac. The program tries 1, 4, 16 and 64 threadgroups of 256 threads per GPU core and prints the best rate.

```bash
build/release/bench/bench_calibrate_ram
```

`--gb` sets the buffer size (default 4), and `--runs` the runs per grid (default 10). `bench/day_one.sh` runs it and passes the result to `info`, `plan` and `generate` as `--bandwidth`.

For example, the M5 Pro read 287.8 GB/s with 4 GB on 2026-11-20, 94% of Apple's 307 GB/s. One threadgroup per GPU core reached 252.5 GB/s, because too few reads were in flight. See ADR-001.

## Engine comparison

`competitors/compare.py` runs scenarios 1 and 2 of the design doc's comparison (ADR-035). Scenario 1 compares MacInfer, llama.cpp, MLX and Ollama with gpt-oss-20b in RAM. Scenario 2 runs MacInfer with a 2 GB and a 4 GB expert cache. Each engine reads its own build of the model:

| Engine | Model | Where |
| --- | --- | --- |
| MacInfer | The official files, repacked | `models/gpt-oss-20b/macinfer/` |
| llama.cpp | `gpt-oss-20b-MXFP4.gguf` from ggml-org/gpt-oss-20b-GGUF, 12.1 GB | `models/competitors/gguf/` |
| MLX | mlx-community/gpt-oss-20b-mxfp4-bf16, 13.8 GB | `models/competitors/mlx-gpt-oss-20b-mxfp4-bf16/` |
| Ollama | `gpt-oss:20b`, about 13 GB | The Ollama model folder |

Install the engines and get the models once. The Ollama server must run (`brew services start ollama`):

```bash
brew install llama.cpp ollama
uv tool install mlx-lm
uvx --from huggingface_hub hf download ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf --local-dir models/competitors/gguf
uvx --from huggingface_hub hf download mlx-community/gpt-oss-20b-mxfp4-bf16 --local-dir models/competitors/mlx-gpt-oss-20b-mxfp4-bf16
ollama pull gpt-oss:20b
```

Then build the release preset, connect the power adapter, close the other apps and run:

```bash
uv run bench/competitors/compare.py --out bench/results/engine-comparison-<chip>-<RAM>-<date>
```

The script writes `summary.md`, `results.json` and the raw output of each run. The folder stays on the Mac that measured it, out of git. The header of the script defines each measurement. The engines run one at a time, and the script unloads the Ollama model before the other engines run.

## Prompts

The design doc's metrics use three prompts (section "Benchmark against other engines", "Metrics").

| File | gpt-oss-20b tokens | Text | Metric |
| --- | --- | --- | --- |
| `p32.txt` | 32 | A short question about hash tables | Decode speed: 256 new tokens after this prompt |
| `p1024.txt` | 1,024 | An instruction to summarize, then the first part of the main README | Prefill speed |
| `p8192.txt` | 8,192 | An instruction to review code, then C++ files of the expert store and the tokenizer | Prefill speed |

The counts are tokens of the file text alone, with no special tokens. An engine that puts the text in its chat format adds the template's tokens. The test `GptOssTokenizer.BenchmarkPromptsHaveTheirTokenCounts` checks the counts.

`tools/make_prompts.py` wrote the files on 2026-11-15 from the repository's own text, so the prompts have no license questions. The files must stay the same, or results stop being comparable. The script therefore keeps a file that exists, unless you pass `--force`.

### Quality test

`quality.jsonl` holds 100 questions for `bench_v4_quality`, 20 of each kind:

- Word problems with integer arithmetic.
- The day of the week some hundreds of days away.
- The output of a small Python program.
- The tallest or shortest person from shuffled comparisons.
- A list in alphabetical order, or a count of numbers past a limit.

`uv run tools/quality.py make` wrote it on 2026-11-24 with a fixed seed. The script computes every answer, so each answer is right by construction. Each question asks for a last line "Answer: <answer>". The file must stay the same, or results stop being comparable, so the script keeps it unless you pass `--force`.

To compare a routing with the exact model, run each one, then grade both:

```bash
build/release/bench/bench_v4_quality models/deepseek-v4-flash-0731 exact.jsonl --cache-bonus 0
```

```bash
build/release/bench/bench_v4_quality models/deepseek-v4-flash-0731 bonus.jsonl --cache-bonus 0.32
```

```bash
uv run tools/quality.py grade exact.jsonl bonus.jsonl
```

The grade lists the right answers per kind and the wrong answers. For two runs, it also counts the questions that only one run got right, with the p-value of a sign test on them. The results of 2026-11-24 are in [ADR-059](../docs/adr/ADR-059-v4-quality-test.md).

### DSpark acceptance

`dspark.jsonl` holds 16 chat prompts for `bench_v4_dspark`: 6 code, 5 prose, 1 JSON and 4 questions of the quality test. The drafter needs 3.9 GB of RAM and the main model most of the rest, so the two run one after the other. Stop every other model process first, `macinfer serve` included.

Decode the prompts on the GPU. Each answer has up to 400 new tokens:

```bash
build/release/bench/bench_v4_dspark record models/deepseek-v4-flash-0731 dspark-record
```

Replay the drafter on the CPU. It takes about 150 ms per block:

```bash
build/release/bench/bench_v4_dspark draft models/deepseek-v4-flash-0731 dspark-record drafts.jsonl
```

Print the acceptance:

```bash
uv run tools/dspark.py drafts.jsonl dspark-record
```

The results of 2026-11-25 are in [ADR-063](../docs/adr/ADR-063-v4-dspark-acceptance.md).

## Tokenizer

`bench_tokenizer` and `competitors/tokenizer_speed.py` take the same arguments. Each `--set` is one set of text. The commands below are for zsh, the default macOS shell.

```bash
SETS=(--set code build/release/_deps/metalcpp-src/**/*.hpp build/release/_deps/pcre2-src/src/*.c --set prose build/release/_deps/pcre2-src/doc/*.txt build/release/_deps/googletest-src/**/*.md --set mixed tests/data/gpt-oss-20b/tokenizer_cases.jsonl)
```

```bash
build/release/bench/bench_tokenizer models/gpt-oss-20b/tokenizer.json $SETS
```

```bash
uv run --with tiktoken bench/competitors/tokenizer_speed.py models/gpt-oss-20b/tokenizer.json $SETS
```

| Set | Text | Size |
| --- | --- | --- |
| `code` | The metal-cpp headers and the PCRE2 C sources, 174 files | 4.2 MB |
| `prose` | The PCRE2 text manuals and the GoogleTest Markdown pages, 31 files | 1.3 MB |
| `mixed` | The 10,000 tokenizer test strings: many languages, emoji, unusual whitespace | 0.39 MB |

Encode speed in MB/s on one thread, best of 10 runs. Measured on 2026-11-15 on the M1 Pro, release build. All rows give the same token IDs: the checksums are equal. Each MacInfer row adds one change to the row above it.

| Tokenizer | `code` | `prose` | `mixed` |
| --- | --- | --- | --- |
| MacInfer, first build: PCRE2 interpreter | 11.0 | 12.7 | 7.0 |
| MacInfer, PCRE2 JIT ([ADR-002](../docs/adr/ADR-002-pcre2-jit.md)) | 25.6 | 28.3 | 10.6 |
| MacInfer, look up the raw bytes of a piece, with no conversion to the GPT-2 form | 29.5 | 32.1 | 11.7 |
| MacInfer, flat hash tables instead of `std::unordered_map` | 33.3 | 40.2 | 15.6 |
| MacInfer, work buffers shared by all pieces, every piece through the heap | 40.1 | 47.3 | 21.4 |
| MacInfer, a scan instead of the heap for pieces up to 32 bytes | 44.4 | 54.3 | 25.5 |
| MacInfer, `pcre2_jit_match` after the first match | 47.1 | 57.4 | 26.3 |
| tiktoken 0.14.0 | 22.0 | 26.7 | 14.9 |
| Hugging Face tokenizers 0.23.3 | 4.3 | 4.2 | 3.4 |

[ADR-003](../docs/adr/ADR-003-bpe-speed.md) explains the BPE changes. The "every piece through the heap" row is the final merge code with `--scan-limit 0`, so it also has two small changes from that step: one-byte pieces skip the lookups, and a heap entry keeps its merge result, which saves a second lookup.

The Python rows include the cost of the Python call, which is small for documents of 64 KiB and more.

`--scan-limit` sets the longest piece that merges with a scan. Measured before the last row, best of 5 runs:

| `--scan-limit` | `code` | `prose` | `mixed` |
| --- | --- | --- | --- |
| 0: heap only | 40.1 | 47.3 | 21.4 |
| 8 | 42.0 | 49.7 | 23.4 |
| 16 | 44.1 | 54.1 | 25.0 |
| 32: the default | 44.2 | 54.2 | 25.6 |
| 128 | 44.5 | 54.1 | 25.5 |
| No limit: scan only | 41.3 | 54.0 | 25.5 |

The scan is faster for short pieces. Code has some long pieces, such as lines of `=` characters, and there the scan is slower than the heap. A 1 MiB run of one letter takes the scan about 10^12 steps, so the heap stays for long pieces.

Now the pre-split takes about half of the encode time (92 MB/s alone, 47 MB/s for the whole encode on `code`). The next step is a pre-split written by hand for the gpt-oss pattern. ADR-002 explains why that waits. A 10,000-token prompt takes about 0.8 ms to encode.
