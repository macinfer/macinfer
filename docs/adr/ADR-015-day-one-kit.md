# ADR-015: One script for the day-one measurements, and cold reads without sudo

Date: 2026-11-16
Status: Accepted

## Context

The M5 Pro arrives at the end of November 2026. The design document's "Day one" section lists what to install and measure there first. The measurements so far came from many commands with hand-picked options. Two of them went wrong in this way on the M1 Pro:

- The first SSD numbers came from a file that macOS still held in part in its file cache. `F_NOCACHE` does not bypass pages that the cache already holds, so those reads come from RAM. The `bench_ssd_read` comment said to run `sudo purge`. That needs a password, and it empties the cache of every file.
- The docs called the M1 Pro's SSD 1 TB. System Information shows a 512 GB drive (APPLE SSD AP0512R).

ADR-010 supports every Mac from the M1 Pro on. So the same measurements must run on any of them, in the same way.

## Decision

1. `core/file_io` gets `cached_fraction()` and `drop_cached_pages()`. The first maps the file read-only and counts its resident pages with `mincore`. The second calls `fsync`, so no write is lost, then `msync` with `MS_INVALIDATE` on a mapping of the whole file, as `vmtouch -e` does. That needs no root, and other files keep their pages.
2. `bench_ssd_read --cold` drops the file first and prints how much of it was cached. `bench_file_cache [--drop] <file>...` does the same for any file.
3. `bench/day_one.sh` runs every measurement that works without the Metal kernels and writes them to `bench/results/day-one-<chip>-<RAM>-<date>/`, with a `summary.md`. It records the machine, with the SSD model from System Information. Then it runs the release tests, cold SSD reads, `bench_cpu_ops`, `macinfer info` and `plan`, and `generate --cpu` with a profile and a trace. It also replays the trace at several cache sizes and guess counts.
4. The script compares the greedy answer of `p32.txt` with the SHA-256 of the M1 Pro's answer. The CPU runner computes the same sums in the same order on every chip, so a different answer means a fault. ADR-018 corrects this: the prompt holds the date, so the check is valid only with the date of the stored answer. The script now passes that date.
5. It adapts to the machine. The cache-size runs add the automatic size only with 24 GB of RAM or more, because a 16 GB Mac swaps with it. Without the weights, it prints the download and repack commands and stops. It does not download 13.8 GB by itself.
6. `bench_cache_hit_rate` now takes the engine's cache-policy settings as its defaults. Before, it kept its own (halving 1,000, rebalance 256), so a replay with no options no longer showed what a run does after ADR-012.

The dry run on the M1 Pro (`bench/day_one.sh --quick`, about 80 seconds) gave:

| Measurement | Result |
| --- | --- |
| Cold SSD reads, 1 / 4 / 8 / 16 in flight | 4.19 / 5.47 / 5.41 / 5.23 GB/s |
| `generate --cpu`, `p32.txt`, 4 GB cache | 10.9 tokens/s decode, 60 ms compute and 31 ms expert wait per token |
| Greedy answer of `p32.txt` | The same as the stored M1 Pro answer |
| Replay, 4 GB with 4 guesses / all experts | 7.11 / 0.49 misses per token |

The cold SSD gave 5.47 GB/s at 4 in flight here, and 6.1 GB/s in the runs of ADR-012. The script measures it each time, and passes the value to the profile and the replay.

## Alternatives Considered

- `sudo purge` before each measurement. It needs the owner's password in a script, and it empties the cache of the whole system, so other programs slow down.
- A file larger than the RAM, read once. It costs disk space and time, and cannot work for the expert file itself.
- Notes in the README instead of a script. A list of commands on a new Mac is easy to run in another order, or with other options.

## Consequences

- On day one, a single command gives numbers that are cold, comparable with the M1 Pro, and kept together with the machine's description.
- On the 24 GB M5 Pro, the automatic cache is expected to hold all gpt-oss-20b experts. Then the generate runs there show, for the first time, the cost with no SSD reads.
- The calibration kernel for the real RAM limit, and every GPU number, still need Xcode. The script gains those steps with the kernels.
- The M1 Pro answer can change on purpose, for example with a new kernel or other sampling. Then the stored SHA-256 must change in the same commit.
