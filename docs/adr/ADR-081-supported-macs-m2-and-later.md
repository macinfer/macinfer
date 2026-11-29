# ADR-081: Support every Apple silicon Mac from the M2 family on

Date: 2026-11-29
Status: Accepted

## Context

ADR-010 made the M1 Pro the oldest supported Mac. It was the development Mac until 2026-11-20. Since then, development and every measurement run on the M5 Pro, and no M1 Mac tests the engine any more.

On 2026-11-29 the owner dropped the M1 Pro ("will no longer support M1 PRO") and chose the M2 family as the new minimum.

The M2 family adds features that the engine can use:

- CPU: BF16 and Int8 matrix instructions (`hw.optional.arm.FEAT_BF16` and `FEAT_I8MM` are 1).
- GPU: the Apple 8 family of Metal.

## Decision

1. The oldest supported Mac is the M2 family: the M2, M2 Pro, M2 Max and M2 Ultra. Every later Apple silicon chip is supported too.
2. New work needs no M1 path. A feature that every M2 chip has needs no runtime check.
3. A feature of a chip newer than the M2 is used only behind a runtime check, as ADR-010 says. The M2 path stays correct.
4. The build keeps the default instruction set of Apple clang for arm64. A change of the build target is a separate decision with its own benchmark.
5. The existing M1 paths and the M1 Pro numbers in the docs stay until a change removes them on purpose. The numbers keep their label "M1 Pro".
6. A value that depends on the machine still comes from the machine, and a number measured on one Mac is still a default (ADR-010, point 3).

## Alternatives Considered

- Keep the M1 Pro. No M1 Mac runs the tests any more, so its paths would go untested.
- Make the M5 Pro the minimum. The owner chose the M2 family.

## Consequences

- ADR-010 is superseded. Its points on runtime checks and machine values carry over.
- The bfloat16 caches of Inkling-2-Mini (ADR-080) need no M1 path. The Inkling-2-Mini kernels already read their weights as `bfloat`.
- Tests run on the M5 Pro. A test on an M2 Mac is still open.
