# ADR-093: New model families use shared CPU code, Qwen 4 first

Date: 2026-12-05
Status: Accepted. ADR-095 replaces decision 4: every family now uses the shared server.

## Context

The rule of ADR-091 keeps the GPU code of each family apart. But DeepSeek-V4 and Inkling-2-Mini also keep their own copies of CPU code: the memory watch step of ADR-056 and the whole server of ADR-077. A third copy for Qwen 4 gives each fault three places to fix. The shared server of this ADR was copied before ADR-089, and it missed the fixes of ADR-089 until they were ported. On 2026-12-05 the owner chose shared code, with Qwen 4 first.

## Decision

1. GPU code paths and kernels stay per family. CPU code that runs once per token or once per request goes into shared helpers.
2. `experts::CacheWatch` holds the memory watch step. It reads the swap reads of macOS, feeds the watch, and calls the runner's shrink function. Each runner still chooses the block that goes back and the smallest cache.
3. `src/server/shared/` holds one server for all families: the Messages API, the Chat Completions API of ADR-089, the engine, the control API and the HTTP side. A family gives a `ChatFormat` and an `OutputParser` (`server/shared/format.hpp`).
4. A new family uses the shared code from its start. DeepSeek-V4 and Inkling-2-Mini keep their copies, and each one moves later in its own change, with its own measurements.

## Alternatives Considered

- A third copy for Qwen 4. Each fault then needs three fixes.
- Move all families to the shared code now. That changes the code of DeepSeek-V4 and Inkling-2-Mini without their own measurements, against the rule in `CONTRIBUTING.md`.

## Consequences

The numbers come from the M5 Pro (24 GB), macOS 27.2.1, Xcode 27.3 beta 2 and the release build.

- Memory watch: with Docker running and the swap full, Qwen 4 decoded at 16.43 tokens/s with the watch and at 4.95 tokens/s without it. Both runs gave the same tokens.
- Shared server: Claude Code in print mode ran a tool and answered correctly. The `openai` SDK script of ADR-089 passed, and a tool result turn reused 231 of 262 prompt tokens.
- ADR-095 records the move of DeepSeek-V4 and Inkling-2-Mini to the shared server.
