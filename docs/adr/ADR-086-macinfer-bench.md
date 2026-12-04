# ADR-086: `macinfer bench` runs the same work on every Mac

Date: 2026-12-03
Status: Accepted

## Context

The project wants speeds from Macs other than the one 24 GB Mac it was built on: for the sizing calculator, and for the launch. Users with a Homebrew install had no command for that.

- The bench programs and `bench/day_one.sh` need a source build with full Xcode, and `day_one.sh` also needs the gpt-oss-20b repack.
- `macinfer generate` prints speeds, but its prompt, sampling and answer length change from run to run. So two Macs never do the same work.
- `bench/prompts/p1024.txt` is a fixed prompt of 1,024 gpt-oss-20b tokens. It comes from the repository's own text, and the bench README says that it must never change.

## Decision

1. `macinfer bench <model_dir> [--json] [--cache-gb GB] [--cache-bonus B]` runs gpt-oss-20b, Inkling-2-Mini and DeepSeek-V4.
2. A run reads `p1024.txt` as raw text, without a chat format. It then writes 256 tokens with greedy sampling and no stop token, so every run writes all 256. The context is 4,096 positions.
3. The runners get the defaults of `generate`: the automatic expert cache, prefetch and the memory watch. DeepSeek-V4 also gets the cache bonus 0.32. A run starts from an empty cache, so the time to first token holds the first expert reads from the SSD.
4. CMake copies `p1024.txt` into the program at configure time (`src/profile/bench_prompt.cpp.in`), so a Homebrew install needs no file. The test `BenchPrompt.IsTheBenchmarkPromptFile` compares the two byte for byte.
5. The output gives the Mac (chip, GPU cores, RAM and macOS), the model, and the prompt and decode speeds. It also gives the swap traffic, the expert cache before and after the run, and one summary line to post. `--json` gives the same facts as one JSON object. `core/system_info` reads the RAM size and the macOS version through `sysctl`.
6. When the memory watch made the cache smaller, the run counts as under memory pressure. The summary line then ends with "memory pressure: the expert cache shrank from A to B GB", and a warning asks for a new run with fewer apps. Swap traffic is printed as a fact but does not count.
7. Each command runs once. A second, warm run needs a reset to position 0, and the gpt-oss runner has none.
8. The CLI tests share `tests/cli/run_macinfer.hpp`, which runs the program. `BenchCommand` tests the errors, `BenchReport` the summary line and the JSON, and `SystemInfo` the two `sysctl` facts.

## Alternatives Considered

- Ask users to run `bench/day_one.sh`. It needs a source build, full Xcode and the gpt-oss-20b weights.
- The chat format and each model's stop token. The answer length then depends on the model's words. The conversation of Inkling-2-Mini also refuses to run without its stop token.
- The two metrics of the design doc as two runs: `p1024.txt` for the prompt and `p32.txt` for decode. That needs a reset between the runs, which the gpt-oss runner lacks.
- Swap traffic of 1 GiB or more as memory pressure. In the measured runs below, every run swapped 3 to 13 GB, also the Inkling-2-Mini run that matched its quiet-Mac speed. ADR-056 found the same: swap reads alone do not slow the engine.
- A fixed cache during the run, with no memory watch. Under pressure, macOS then moves other apps to swap, and the speeds still fall.

## Consequences

The runs used the M5 Pro (24 GB) on 2026-12-03, with macOS 27.2.1, Xcode 27.3 beta 2 and the release build. Other apps and two other Claude sessions were open. Before each run, the command waited 60 s.

| Model | Prompt | Decode | Expert cache | Swap in the run |
| --- | --- | --- | --- | --- |
| gpt-oss-20b | 1,024 tokens, 3.25 s, 315 tokens/s | 56.9 tokens/s | every expert in RAM | 0.78 GB in, 2.33 GB out |
| Inkling-2-Mini | 1,133 tokens, 2.43 s, 466 tokens/s | 25.1 tokens/s | 14.31 GB, then 13.23 GB | 2.52 GB in, 1.93 GB out |
| DeepSeek-V4-Flash, bonus 0.32 | 1,044 tokens, 11.48 s, 91 tokens/s | 8.4 tokens/s | 9.00 GB, then 9.00 GB | 6.38 GB in, 6.20 GB out |

- Inkling-2-Mini matches its earlier records: 24.8 to 25.0 tokens/s decode (ADR-076), and 490 tokens/s for 1,024 prompt tokens (ADR-075).
- The other two numbers differ from the README. The decode follows 1,024 tokens of context, not 32, and the time to first token holds the first expert reads.
- Without the pause, the runs varied much more:
  - Three Inkling-2-Mini runs gave 146, 340 and 34 tokens/s for the prompt, and 18.9, 26.7 and 17.4 tokens/s for decode. Their caches ended at 8.32, 13.23 and 9.40 GB.
  - One DeepSeek-V4-Flash run failed after 178 s: "layer 0 of a pass: the GPU did not finish in time". The prompt pass waits at most 60 s for one layer.
  - Run alone, DeepSeek-V4-Flash passed in 91 s, while macOS wrote about 37 GB to swap. Its cache shrank from 9.00 to 7.57 GB, and it decoded 6.6 tokens/s.
- So a result is only as good as the state of the Mac. The summary line carries the cache change, so a reader sees a run under pressure.
- Not done: a collected table of posted results, and a second, warm run.
