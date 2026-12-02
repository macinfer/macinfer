# ADR-083: `macinfer serve` accepts messages with the role system

Date: 2026-12-02
Status: Accepted

## Context

Claude Code can use `macinfer serve` as its API. `ANTHROPIC_BASE_URL` points it to the server, and `ANTHROPIC_MODEL` and the three `ANTHROPIC_DEFAULT_*_MODEL` variables name the loaded model. A test on 2026-12-02 ran Claude Code 2.1.329 with an empty configuration folder (`CLAUDE_CONFIG_DIR`), through a proxy that logged each request.

- Claude Code sends its environment section (9,266 characters: working folder, platform, shell) as a message with the role `system` in `messages`. The message comes right after the first user turn.
- In the 6 requests of one task, the message kept that place and the same text. The first request gives the text as a block, and later requests give it as a string.
- Both request parsers took only the roles `user` and `assistant`, and the last message had to be the user's. Every request got 400 ("messages: the role is user or assistant") in less than 0.1 s.
- Claude Code tried again 6 times with fewer beta headers and got the same error. `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` does not remove the message. ADR-062 lists the same 400 for the append-only mode of dsh.

The two official formats differ:

- The template of Inkling-2-Mini (`chat_template.jinja`) writes a system message at any place, with its own role token. It adds no prompt for the answer, because the model writes its own role token.
- `encoding_dsv4.py` of DeepSeek-V4 writes the text of a system message without a token. When an assistant message follows a user turn, or the conversation ends there, `render_message()` adds `<｜Assistant｜>` after that turn. After a user turn and a system message, the prompt has no point where the answer starts.

## Decision

1. Inkling-2-Mini (`server/inkling2/request.cpp`): a message with the role `system` keeps its place in the conversation, as the template writes it. System messages can come after the last user turn, but the last other message must be the user's.
2. DeepSeek-V4 (`server/anthropic.cpp`): the text of each `system` message joins the system prompt at the start, after the `system` field, with a blank line between texts. The message leaves the conversation, so the user turns around it become one turn, as `merge_tool_messages()` does.
3. With both rules, the prompt of Claude Code grows only at its end. Its system message keeps its place and its text in every request, so the server reads only the new part.
4. A request of system messages alone gets 400, and so does a request whose last other message is an assistant turn. Any other role gets 400 with "messages: the role is user, assistant or system".
5. The tests `Inkling2Request.KeepsSystemRoleMessagesInPlace` and `AnthropicRequest.JoinsSystemRoleMessagesIntoTheSystemPrompt` render two requests of one conversation. The second prompt must start with the first one, up to the end of its last turn.

## Alternatives Considered

- The DeepSeek-V4 rule for both models. It is one rule, and it works for Claude Code. But for Inkling-2-Mini it moves text away from the place where the client put it, and the template has a place for that text. A client that adds a system message later in a conversation, as the append-only mode of dsh does, then changes the start of the prompt. The server reads the whole prompt again for that request.
- The Inkling-2-Mini rule for both models. For DeepSeek-V4, the prompt then has no `<｜Assistant｜>` before the answer, because `render_message()` writes none there.
- The role `latest_reminder` of `encoding_dsv4.py` for DeepSeek-V4, with its own token. The encoding README describes it as a reminder of facts such as the date and the locale. Its test `test_input_3.json` puts one short line of date, city, app and language before the user turn. The text of Claude Code is 9,266 characters of instructions after the user turn, so the system prompt fits it better.
- A proxy in front of the server that moves the message. The test used one, and it worked. But every user then has to run it.

## Consequences

The runs used the M5 Pro (24 GB) on 2026-12-02, with macOS 27.2.1 and Xcode 27.3 beta 2. They used the release build of this change and Claude Code 2.1.329. Each server used its automatic expert cache, with other apps open. The times are those that Claude Code reports. There were three tasks:

- a reply of one word
- a fix of a failing test in a small Python project: read, edit, and run the tests
- a follow-up with `--continue`: add a test and run the tests

| Model and expert cache | Task | Turns | Time | Input tokens read / reused |
| --- | --- | --- | --- | --- |
| Inkling-2-Mini, 9.46 GB (60% of the experts) | One word | 1 | 21.1 s | 13,410 / 0 |
| Inkling-2-Mini | Fix the test | 7 | 56.3 s | 14,292 / 70,767 |
| Inkling-2-Mini | Follow-up | 6 | 51.1 s | 874 / 93,156 |
| DeepSeek-V4-Flash, 8.57 GB (6% of the experts), bonus 0.32 | One word | 1 | 93.2 s | 11,941 / 0 |
| DeepSeek-V4-Flash | Fix the test | 6 | 235.2 s | 12,871 / 50,374 |

- Both models found the bug (`split(" ")` instead of `split()`), fixed it, and ran the tests, which passed. Every request got 200.
- After the first request of a task, a tool round took 3.0 to 14.0 s with Inkling-2-Mini and 21.9 to 47.3 s with DeepSeek-V4-Flash.
- Server version 0.1.0 gave the same reuse with Inkling-2-Mini behind a proxy that moved the system message to the start. Its follow-up read 726 of 46,293 input tokens. So the place of the message does not change the speed for Claude Code.
- A new conversation reads the whole system prompt and tools of Claude Code again: 21 s with Inkling-2-Mini and 93 s with DeepSeek-V4-Flash. The server keeps the state of conversations, not of a start that many conversations share. A later ADR can decide about a shared start.
- For DeepSeek-V4, a client that adds a system message later in a conversation changes the start of the prompt. The server then reads the whole prompt again for that request.
- The change touches only the two request parsers, not the engine, so no speed benchmark ran before and after it.
- Not done: the tools that Claude Code loads later through its ToolSearch tool. Their results hold `tool_reference` blocks, which the server shows as "[Unsupported tool_reference]". Claude Code also prints `[claude-code:unrecognized_model]` for a model name that it does not know, but the message has no effect.
