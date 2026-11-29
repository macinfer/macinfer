# ADR-001: Machine baseline

Date: 2026-11-20
Status: Accepted

## Context

The performance model in the design document needs two measured numbers from the target Mac: the RAM read speed and the SSD read speed. The estimates in the document used Apple's 307 GB/s for RAM and 6.5 GB/s for the SSD.

These are the facts of the M5 Pro, from the day-one run `bench/results/day-one-apple-m5-pro-24gb-20261120-1429` and from `bench_calibrate_ram` on the same day:

| Fact | Value |
| --- | --- |
| Machine and chip | MacBook Pro (Mac17,8), Apple M5 Pro: 6 and 12 CPU cores, 20 GPU cores |
| RAM | 24 GB |
| SSD size | 1 TB, APPLE SSD AP1024Z |
| macOS build | 27.2.1 (26B131) |
| Xcode version | 27.3 beta 2 (27C5035i), with Apple clang 21.0.0 and Metal 32023.925 |
| `recommendedMaxWorkingSetSize` | 19.07 GB |
| SSD read speed, cold reads of one expert record at random offsets | 7.7 to 8.1 GB/s with 1 read in flight, 11.0 to 14.1 GB/s with 4, 13.2 to 14.1 GB/s with 8 or 16 (two runs) |
| GPU read speed from RAM (calibration kernel) | 287.8 GB/s, 94% of Apple's figure |

The design doc planned a sequential read of a 32 GB file for the SSD. The expert reads of `bench_ssd_read` replaced it, because they measure the pattern that the engine uses (ADR-015).

## Decision

1. The performance model of the M5 Pro uses 288 GB/s for RAM and 13 GB/s for the SSD with 8 reads in flight. Apple's 307 GB/s stays the default only on a Mac where the calibration kernel has not run.
2. Each Mac measures its own numbers (ADR-010). `bench/day_one.sh` runs the calibration kernel and passes its result as `--bandwidth` to `info`, `plan` and `generate`. A number from one Mac is never a constant in the code.
3. The expert cache keeps its automatic size (README, "Expert cache size"): the Metal budget minus the fixed weights, the KV cache and 1 GiB of margin, at most the size of all experts.

## Alternatives Considered

- Keep Apple's figure for the model. It is the peak of the memory bus. With it, every kernel looks 6% slower than the limit that it can reach.
- Measure the RAM with a CPU loop. The decode kernels run on the GPU, and the CPU cores reach less: `bench_cpu_ops` reads at most 245 GB/s on this Mac.

## Consequences

- For gpt-oss-20b, the decode ceiling of the M5 Pro is 77.6 tokens/s at 288 GB/s, not 82.8 at 307. The milestone 4 target of 70% of the limit becomes about 54 tokens/s.
- On this Mac, the automatic cache holds all gpt-oss-20b experts. A larger model, for example DeepSeek-V4-Flash, does not fit, and its speed depends on the SSD numbers above.
- The SSD speed with 4 reads in flight changed between two runs on the same day, from 11.0 to 14.1 GB/s. The speed with 8 or 16 reads in flight stayed at 13 to 14 GB/s. A later ADR on the prefetch depth for this Mac uses repeated runs.
- `profile-report` still uses Apple's figure unless the run passes `--bandwidth`. A later change can store the calibrated number, so that every command uses it.
