# ADR-099: `macinfer serve` forces the decision call of the fx safety reviewer

Date: 2026-12-13
Status: Accepted

## Context

fx is a coding agent for the terminal. It connects to a custom server with one of three protocols: `openai-chat-completions`, `openai-responses` or `anthropic-messages`. `macinfer serve` answers all three at `http://127.0.0.1:8740/v1`. A test on 2026-12-13 ran fx 0.0.20 against the HTTP code of the server, through a proxy that logged each request. A test build served the Qwen 4 format with the scripted fake model and the byte tokenizer of the server tests, so the test needed no weights.

- A tool round worked on all three protocols. fx sent each answer back in the shape that the server wrote: `reasoning_content` on Chat Completions, a reasoning item with `encrypted_content` on Responses, and a thinking block with its signature on Messages. The turn with the tool result reused about 25,800 of 25,900 prompt tokens and read 87.
- fx starts in its auto permission mode. It sends each action that its rules leave open, for example a shell command outside the workspace, to a safety reviewer. The reviewer is a second request to the same model with one tool, `permission_decision`. fx takes a decision only from an answer with exactly one call of that tool. Any other answer holds the action, and the model gets the tool result "Safety reviewer unavailable; action held".
- With `"tool_choice_mode": "send"` in the fx configuration, the reviewer sends `tool_choice: "required"` on Chat Completions and Responses, and `{"type": "any"}` on Messages.
- Chat Completions and Responses refused `required` with 400 (ADR-089, ADR-090). The Messages route ignored every `tool_choice`, so the model could answer in text. In the test, every action that needed a review stayed held until fx stopped at its step limit. fx did not run the action, so it fails closed.
- With the default `"tool_choice_mode": "omit"`, fx sends no `tool_choice`. The reviewer then works only when the model picks the tool by itself.

ADR-089 refused `required` because the call of Inkling-2-Mini starts with the free text of the function's name. So no format can force "some call" for every model. That reason holds for a request with several tools. With one tool, `required` means "call this tool", and every format already forces a named function.

## Decision

1. Chat Completions and Responses: `tool_choice: "required"` with exactly one function tool is the named call of that tool (`required_tool_choice()` in `server/openai.hpp`). The engine writes the opening of the call after the reasoning, as for a named function (ADR-089). With no tool or with several tools, the request still gets 400, with a message that says why.
2. The Responses route repeats `"tool_choice": "required"` in its response object, as the client wrote it.
3. The Messages route reads `tool_choice` (`server/shared/request.cpp`):
   - `{"type": "auto"}`: the model decides.
   - `{"type": "none"}`: the same as `none` on Chat Completions.
   - `{"type": "tool", "name": ...}`: the named call, when the tools' message shows that tool.
   - `{"type": "any"}` with one tool: the named call of that tool.
   - The route refuses no request for its `tool_choice`, because it ignored every `tool_choice` before this ADR. What the server cannot force stays `auto`: `{"type": "any"}` with several tools, a named tool that the tools' message does not show, such as a deferred tool (ADR-084), and a type that the server does not know. So a client that worked before still works.
4. The fx setup in `docs/coding-agents.md` uses `"tool_choice_mode": "send"`.
5. Tests: `ChatRequest.RequiredWithOneToolIsTheCallOfThatTool`, `ResponsesRequest.RequiredWithOneToolIsTheCallOfThatTool`, `Qwen4ServerRequest.ReadsTheToolChoiceOfTheMessagesApi`, and `Qwen4ChatServer.TheReviewerOfFxGetsItsDecisionAsACallOnEveryRoute`. The last test sends the request of the reviewer to each route over HTTP. The model starts to answer in text, and each route must give back one call of `permission_decision` and no text.

## Alternatives Considered

- Documentation only: tell fx users to keep `tool_choice_mode` at `omit`. The reviewer then depends on the choice of the model. A thinking model can answer in text, and fx then holds the action. A change in three parsers removes that risk.
- `required` with several tools for the formats whose call starts with fixed tokens. DeepSeek-V4, Qwen 4 and GLM-5 could get the opening up to the name, and the model would pick the name. Inkling-2-Mini cannot, as ADR-089 says. One rule for every family keeps the API the same for every model, and no tested client sends `required` with several tools.
- A 400 for `{"type": "any"}` with several tools on the Messages route, as on the OpenAI routes. The route accepted every `tool_choice` until now, so a 400 could stop a client that works today.
- A new mode `Required` in `ToolChoice` that each format reads. All four formats would need a change, and with one tool the mode does the same as `Function`. The flag `required` keeps only what the client wrote, for the echo of the Responses route.

## Consequences

- fx in auto mode works on every protocol. In the same test with `tool_choice_mode: "send"`, each reviewer request got 200 with one `permission_decision` call and no text. fx cleared the action, the command ran, and the turn ended after three requests.
- Claude Code and other clients of the Messages API now get the `tool_choice` that they ask for, where the server can force it.
- The change touches only the three request parsers, not the engine, so no speed benchmark ran before and after it.
- The other fx features worked without a change in the same test: the model list with `fetch_models`, the effort levels (`reasoning_effort`, `reasoning.effort` and `output_config.effort`), compaction, and images. For a model without `supports_vision`, fx sends a note in place of an image. A first answer after 20 s also worked with a `first_response_ms` of 3 s, because fx counts the keep-alive comments and events of the server.
- Not done: a test of fx with a real model on the M5 Pro, and `required` with several tools.
