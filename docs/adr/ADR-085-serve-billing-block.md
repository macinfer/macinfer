# ADR-085: `macinfer serve` leaves the billing block of Claude Code out of the prompt

Date: 2026-12-03
Status: Accepted

## Context

After ADR-083, each new Claude Code conversation read its whole prompt: 13,410 tokens in 21.1 s with Inkling-2-Mini, and 11,941 tokens in 93.2 s with DeepSeek-V4-Flash. ADR-061 keeps a checkpoint at the end of the system prompt and tools for this case, but no request used it.

- The first block of the system prompt of Claude Code 2.1.329 is a billing line, for example `x-anthropic-billing-header: cc_version=2.1.329.56c; cc_entrypoint=sdk-cli;`.
- A server that only recorded requests got the first request of 3 sessions. The two sessions with the same prompt had ".56c" after the version. The session with another prompt had ".0a6". The rest of the system prompt was the same.
- So the prompt of a new conversation differs from the last one at its first tokens, and no checkpoint lies on the shared path.

## Decision

1. Both request parsers remove a leading "x-anthropic-billing-header:" line from `system` (in a text block or a plain string). If a block holds only that line, the block stays out. If real instructions follow after a newline, those instructions stay.
2. The line is for the billing of Anthropic's API, not for the model, so the answers do not need it.
3. The tests `AnthropicRequest.LeavesTheBillingBlockOutOfTheSystemPrompt` and `Inkling2Request.LeavesTheBillingBlockOutOfTheSystemMessage` check both billing lines, a billing-only system prompt, and a multi-line block.

## Alternatives Considered

- Move the line to the end of the system prompt. The checkpoint is at the end of the system prompt and tools, so a line before that point still breaks the shared path.
- Keep only the part of the line before the version suffix. That depends on more of the line's form, and the line holds nothing for the model.
- A store of checkpoints for starts that many conversations share, apart from the conversations. That is a larger change, and the checkpoint of ADR-061 already serves Claude Code.

## Consequences

The runs used the M5 Pro (24 GB) on 2026-12-03, with macOS 27.2.1 and Xcode 27.3 beta 2. They used the release build and Claude Code 2.1.329 with an empty configuration folder. Each new conversation asked for a reply of one word, after another conversation on the same server.

| Model | Before (ADR-083) | After |
| --- | --- | --- |
| Inkling-2-Mini | 21.1 s, 13,410 tokens read | 6.7 to 9.7 s, 3,139 tokens read, 10,240 reused |
| DeepSeek-V4-Flash | 93.2 s, 11,941 tokens read | 14.6 to 16.2 s, 1,673 tokens read, 10,240 reused |

- The checkpoint is at the end of the last piece of 2,048 tokens before the end of the tools (ADR-061). So a new conversation reads up to 2,047 tokens of the system prompt again.
- With Inkling-2-Mini, the system message of Claude Code comes after the first user turn (ADR-083), so each new conversation reads it again. With DeepSeek-V4, its text sits in the system prompt before the tool list. So a new conversation in another directory or with a changed git status reads the tool list again.
- After Inkling-2-Mini loaded a deferred tool (ADR-084), new conversations still reused 10,240 tokens, in 8.5 and 7.9 s.
- A client that puts other changing text into the system prompt still gets a full read. Only the billing block of Claude Code has a rule.
