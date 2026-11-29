# ADR-010: Support every Apple silicon Mac from the M1 Pro on

Date: 2026-11-15
Status: Superseded by ADR-081 (2026-11-29)

## Context

The design document names the M5 Pro with 24 GB as the target, and development runs on an M1 Pro with 16 GB. On 2026-11-15 the owner set a rule: MacInfer must run on every Apple silicon Mac from the M1 Pro on.

The chips differ in ways that matter to an inference engine:

- CPU instructions. The M2 adds BF16 math instructions, which the M1 Pro does not have (`hw.optional.arm.FEAT_BF16` is 0 on it).
- GPU features. The M5 adds neural accelerators to its GPU cores.
- RAM bandwidth, core counts, SSD speed and memory size. The M1 Pro has about 200 GB/s of RAM bandwidth, and the design document uses 307 GB/s for the M5 Pro.

## Decision

1. The build targets the M1 instruction set, the default of Apple clang for arm64. No flag selects a newer chip.
2. A feature of a newer chip is used only behind a runtime check, and the M1 Pro path stays correct and tested. CPU features come from `sysctl hw.optional.arm.*`, GPU features from `MTL::Device::supportsFamily`. The check runs once, at startup, and picks a function.
3. A value that depends on the machine comes from the machine: the OS reports it, a benchmark measures it, or a flag sets it. A number measured on one Mac is only a default, and the docs say on which Mac it was measured.
4. The M5 Pro stays the performance target of the design document. The M1 Pro is the oldest chip that must work.
5. Every test must pass on the M1 Pro, the oldest supported chip, which is also the development machine today.

## Alternatives Considered

- Support only the M5 Pro. It is simpler, and every kernel can use its newest features. The owner rejected it.
- Build for the newest chip and accept that older Macs fail. Such a binary stops with "illegal instruction" on an older chip.
- One build per chip. The user then has to know which build to take, and every build needs its own tests.

## Consequences

- The CPU runner already meets the rule. It uses NEON with the M1 instruction set, and it takes the expert cache size from the GPU's recommended working set. Grand Central Dispatch adapts to the number of cores.
- The default RAM bandwidth of `macinfer plan` and `macinfer profile-report` was 307 GB/s, the M5 Pro value, on every chip. ADR-011 replaces it with Apple's figure for the chip that runs the command.
- The Metal kernels must run on the M1 Pro GPU. On 2026-11-15 the M1 Pro built pipelines for `matmul2d` with FP4 and FP8 types, but they did not run yet. A kernel that uses an M5 feature needs a second path that works on the M1 Pro.
- Some defaults come from M1 Pro measurements: 4 reader threads, 4 MB chunks, 4 guesses and ranges of 64 rows. Each newer chip needs its own measurement of them, with `bench_cpu_ops`, `bench_ssd_read` and the profile.
- A faster path for a newer chip doubles the code to test. Each one needs a test that compares it with the M1 path.
