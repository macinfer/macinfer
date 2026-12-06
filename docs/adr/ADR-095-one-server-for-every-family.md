# ADR-095: One server for every family

Date: 2026-12-06
Status: Accepted

## Context

ADR-093 put Qwen 4 on a shared server in `src/server/shared/` and kept the copies of DeepSeek-V4 (`src/server/`) and Inkling-2-Mini (`src/server/inkling2/`). Each copy held about 2,600 lines. The copies drifted. ADR-090 added the Responses API to the two old copies on the same day that Qwen 4 merged, and Codex then had no route for Qwen 4. On 2026-12-06 the owner chose to add the Responses API to the shared server and to move both old families in one change.

## Decision

1. The shared server answers `POST /v1/responses` through each format's `chat_request()`, as the Chat Completions route does.
2. DeepSeek-V4 and Inkling-2-Mini each give a `ChatFormat` and an `OutputParser` in `src/server/deepseek_v4/format.hpp` and `src/server/inkling2/format.hpp`. The two old server copies are deleted. The GPU code of each family does not change.
3. A format can keep two things of its own. DeepSeek-V4 tags each kept answer with its thinking mode (`OutputParser::answer_tag`). The template writes a thinking turn and a chat turn in other ways. DeepSeek-V4 also keeps a referenced deferred tool out of its tool list (`ChatFormat::referenced_tools_join`). So the start of its prompt does not change (ADR-084).
4. The model host takes a cache bonus only for a family with cache-aware routing (`ServerOptions::cache_aware_routing`, ADR-057). The other families still refuse a bonus other than 0.
5. The Messages API of Inkling-2-Mini also takes Inkling's own effort names none, minimal and xhigh, as Qwen 4 takes its own.

## Alternatives Considered

- Two changes, one for each family, as ADR-093 planned. The owner chose one change. Before the old code went, a check compared the prompt tokens of the old servers and the new formats. For 16 requests of each family, the tokens were the same.
- Keep the old copies and add the Responses API to the shared server only. Each server fix then still needs three places.

## Consequences

- The server code is one copy. A fix of the HTTP side, the engine or the control API reaches every family.
- Codex can use Qwen 4. With Codex 0.174.0 on the M5 Pro, a task that read, fixed and ran a Python file took 65 s.
- Two small changes of behavior. The shared parser refuses a `tool_use` input that is not a JSON object, and DeepSeek-V4's parser took one. Inkling-2-Mini's Messages API takes three more effort names.
- The speed does not change. On the M5 Pro (24 GB, macOS 27.2.1, Xcode 27.3 beta 2, release build), the Homebrew 0.4.1 server and the new one answered the same streamed requests with greedy sampling. Each pair of answers had the same text. Inkling-2-Mini decoded 26.2 to 27.5 tokens/s on both, and read the same short prompt in 0.67 to 0.86 s. DeepSeek-V4 with the exact router decoded 5.9 to 7.1 tokens/s on both, and read the prompt in 3.45 to 3.51 s.
