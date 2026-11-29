# ADR-018: Benchmark runs fix the date in the prompt

Date: 2026-11-20
Status: Accepted

## Context

The harmony system message of gpt-oss holds the line "Current date: YYYY-MM-DD". `macinfer generate` wrote today's date there, and it had no option to set another date. ADR-015 stores the SHA-256 of the greedy answer of `p32.txt` that the M1 Pro gave on 2026-11-16. `bench/day_one.sh` compares every later run with that value.

On 2026-11-20, the first day-one run on the M5 Pro reported "DIFFERENT". The two answers were the same for the first 382 bytes. These runs on the M5 Pro found the cause:

| Run of gpt-oss-20b on `p32.txt`, M5 Pro | Answer |
| --- | --- |
| Day-one run, 4 GB expert cache and automatic cache | The M5 answer |
| Build with `-ffp-contract=off`, so that the compiler fuses no multiply and add | The M5 answer |
| One prompt token per pass (`--prefill-chunk 1`) | The M5 answer |
| Commit 4a0afe0, the code of the M1 Pro run | The M5 answer |
| Commit 4a0afe0 with the date set to 2026-11-16 | The M1 Pro answer, byte for byte |

The binary calls only the scalar `expf` and `exp` of libSystem, so no vector math library takes part. The check compared two different prompts. With the same prompt, the CPU runner gives the same bytes on both Macs. The M1 Pro build used the Command Line Tools that were installed on 2026-11-16. Their version was not recorded. The M5 Pro build used Apple clang 21.0.0 of Xcode 27.3 beta 2.

## Decision

1. `macinfer generate` gets the option `--date YYYY-MM-DD`. Without it, the prompt has today's date, as before.
2. `render_harmony` accepts only a real calendar date written as YYYY-MM-DD (`is_iso_date`). If `--date` has another value, `generate` stops with exit code 2 before it loads the model.
3. `bench/day_one.sh` passes `--date 2026-11-16`, the date of the stored answer, to every `generate` run.
4. `bench/day_one.sh` writes the Xcode version and the C++ compiler into `machine.txt` and `summary.md`.
5. A script that compares answers from different days passes `--date`.

## Alternatives Considered

- Store a new reference answer for each run. Then the check finds nothing, because it compares a run only with itself.
- Leave the date out of the prompt. The chat template of gpt-oss writes the date line, and the prompt tests compare the engine with that template character for character.
- One fixed date in the engine for all runs. A chat user expects today's date in the prompt.
- An environment variable instead of an option. A setting outside the command line is easy to forget. An option shows in the command, and the script that runs it is in git.

## Consequences

- The day-one check now compares the same prompt on every Mac and on every day.
- The M5 Pro run is evidence for ADR-010 and ADR-015. For gpt-oss-20b on `p32.txt`, the CPU runner gives the same bits on the M1 Pro and on the M5 Pro. The two builds came from different compiler versions.
- A later compiler can still round the scalar code in another way: attention, softmax, SwiGLU and the RMS norm. Then the compiler line in `summary.md` shows what changed.
- The first M5 Pro day-one folder (`day-one-apple-m5-pro-24gb-20261120-1413`) was replaced by a run with the fixed date.
