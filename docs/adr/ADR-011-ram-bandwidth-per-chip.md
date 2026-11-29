# ADR-011: Take the RAM bandwidth limit from Apple's figure for the chip

Date: 2026-11-15
Status: Accepted

## Context

`macinfer info`, `macinfer plan` and `macinfer generate --profile` divide bytes by a RAM bandwidth to show the speed limit of a decode step. The default was 307 GB/s, the M5 Pro's figure, on every Mac. ADR-010 supports every Mac from the M1 Pro on. Their bandwidth goes from 150 GB/s (M3 Pro) to 819 GB/s (M3 Ultra). On this M1 Pro (200 GB/s) the old default promised 82.7 tokens/s for gpt-oss-20b, instead of 53.9.

The design document plans a calibration kernel that measures the real limit on the GPU. It needs the Metal compiler, and Xcode is not installed yet.

## Decision

1. `core/chip_specs` holds Apple's RAM bandwidth figure for each chip from the M1 Pro on, by the Metal device name (for example "Apple M1 Pro"). The M3 Max, M4 Max and M5 Max come in two versions with different memory buses, and the GPU core count picks the version.
2. `metal::Device::info()` reads the GPU core count from the I/O registry (`AGXAccelerator`, property `gpu-core-count`). Metal does not report it. It is the number that System Information shows.
3. Without `--bandwidth`, the commands use the figure for the Mac's chip, and they print where the number comes from. When the chip is not in the table, `plan` stops and asks for `--bandwidth`. `info` and the profile report leave the limit out.
4. `macinfer device` prints the GPU core count and the chip's figure.

The figures were checked on 2026-11-15 against Apple's tech specs and newsroom pages:

| Chip | GB/s |
| --- | --- |
| M1 Pro, M2 Pro | 200 |
| M1 Max, M2 Max | 400 |
| M1 Ultra, M2 Ultra | 800 |
| M2, M3 | 100 |
| M3 Pro | 150 |
| M3 Max, 30-core GPU / 40-core GPU | 300 / 400 |
| M3 Ultra | 819 |
| M4 | 120 |
| M4 Pro | 273 |
| M4 Max, 32-core GPU / 40-core GPU | 410 / 546 |
| M5 | 153 |
| M5 Pro | 307 |
| M5 Max, 32-core GPU / 40-core GPU | 460 / 614 |

For the M1 Ultra and the M4, Apple's pages did not come up in the search, and two spec databases gave these figures.

## Alternatives Considered

- The calibration kernel. It measures what the GPU really reads, which is better than a spec figure. It needs the Metal compiler, so it comes later. Its measurement will then replace the figure on the Macs where it runs.
- A CPU measurement. The CPU of the M1 Pro reads about 118 GB/s (`bench_cpu_ops`), much less than the 200 GB/s of its memory bus. It measures the CPU, not the GPU.
- Keep one default and ask for `--bandwidth`. Every user on another chip then gets a wrong limit until they know to pass the flag.

## Consequences

- On this M1 Pro, `plan` and `info` now show 53.9 tokens/s as the decode ceiling of gpt-oss-20b. The profile report measures compute against 200 GB/s.
- A new chip needs a new table row. Until then, `plan` stops with a message that asks for `--bandwidth`.
- A spec figure is the peak of the memory bus. Real reads reach less, so the limit stays a ceiling, not a prediction.
- The engine now links IOKit, for the GPU core count.
