# ADR-090: `macinfer serve` answers the OpenAI Responses API

Date: 2026-12-05
Status: Accepted

## Context

ADR-089 added the OpenAI Chat Completions API and left the OpenAI Responses API (`POST /v1/responses`) for later. Codex needs it now. Codex 0.174.0 sends every request to `{base_url}/responses`. It removed its Chat Completions support in February 2026 (openai/codex#10157). If a provider sets `wire_api = "chat"`, Codex refuses to start. Against `macinfer serve`, Codex stopped after 5 retries with `unexpected status 404 Not Found`.

Five facts shaped the work. They come from a request that Codex sent to a logging server, and from the source of Codex 0.174.0 (`codex-rs/codex-api/src/sse/responses.rs`, `codex-rs/protocol/src/models.rs`):

- The request holds the same conversation as a Chat Completions request, in another shape. `input` is a list of items: `message` items with the roles `developer` and `user`, and for earlier turns `reasoning`, assistant `message`, `function_call` and `function_call_output` items. Codex sends `store: false` and the whole conversation each time. Its first request had 4 input items and 9 tools, 44,535 bytes.
- The tools are flat: `{"type": "function", "name", "description", "parameters"}`. Codex also sends a `namespace` tool, whose `tools` are functions (its sub-agent tools), and a `web_search` tool, which runs on OpenAI's servers.
- Codex reads each output item from `response.output_item.done`, and it ends the turn at `response.completed`. A stream that closes without it counts as a failure, and Codex retries. `response.failed` is also retried, unless its code is one of a short list, such as `invalid_prompt` or `context_length_exceeded`. `response.incomplete` with a reason other than `interrupted` is an error.
- Codex keeps a reasoning item and sends it back in the next request. It sends `encrypted_content` back, but it leaves out a `content` part of the type `reasoning_text`. Without the reasoning, the answer memory of ADR-089 still finds the model's own tokens by the text, the calls and the prompt hash.
- Codex keeps every item in its history and sends it again in each request. An item that the server refuses once is refused in every later request of that session. Codex can put more than conversation in the history: images in tool outputs (its `view_image` tool), `additional_tools`, `configuration_update`, and, with remote compaction, `compaction` items. Remote compaction is on only for OpenAI's own provider. For any other provider, Codex compacts with a normal turn and writes the summary as user messages.
- Codex counts only events against its idle timeout (`stream_idle_timeout_ms`, 300 s by default). The `eventsource-stream` reader skips comment lines, so the keep-alive comments of the other routes do not reset the timer.

## Decision

1. Both servers answer `POST /v1/responses`. `server/responses.hpp` reads the request into the `ChatRequest` of ADR-089 and writes the events. It knows no model. Each server maps the `ChatRequest` with its own `chat_messages_request()`. The route then shares the prompt tokens, the answer memory, the engine, the queue and the efforts with the Chat Completions route. A conversation gives the same prompt through both OpenAI APIs.
2. The input items:
   - `message` with the role `system`, `developer` or `user`: a turn of that role. A message can leave out `type`. Content is a string or an array of `input_text`, `output_text` or `text` parts, which join with blank lines. An image, file or audio part gets 400.
   - `reasoning`, assistant `message` and `function_call` items in a row: one assistant turn, with its reasoning, its text and its calls.
   - `function_call_output`: a tool turn with the `call_id` of its call. Its output is a string or an array of parts. An image, file or audio part in it becomes a short note, for example `(an image: this model reads text only)`. The output comes back in every later request, so a 400 here stops the session.
   - `additional_tools`: its tools join the request's tools, as item 4 says. A tool that the request has already is skipped.
   - `configuration_update`: ignored. The request's own `reasoning` field sets the effort.
   - `compaction`, `context_compaction` and `compaction_trigger` get 400 with a message that says to leave `capabilities.remote_compaction` unset, so Codex compacts with a normal turn.
   - `instructions`: a system turn before the input. A string `input` is one user turn.
   - Every other item type gets 400 that names it. `item_reference` gets 400 that says that the server keeps no responses.
3. The reasoning: the reasoning item of an answer carries the model's reasoning in `content` as a `reasoning_text` part. When `include` names `reasoning.encrypted_content`, the item also carries `encrypted_content`: `macinfer:` and the same text. A reasoning item that comes back gives its text to the prompt from `encrypted_content` with that prefix, else from its `reasoning_text` parts. A summary is not the reasoning, and an `encrypted_content` without the prefix, for example from OpenAI's servers, gives nothing. The answer memory then finds the model's own tokens by the text and the calls, as in ADR-089.
4. The tools:
   - `function`: the same tool as a Chat Completions function, `{"name", "description", "parameters"}`.
   - `namespace`: each of its function tools joins the tools by its own name. When a function outside the namespaces, or an earlier tool, has that name, the model sees the tool as `<namespace>__<name>` instead. The server keeps the namespace and the own name of each such tool. A call goes back as a `function_call` item with the tool's own name and its `namespace`, so Codex finds its handler. A `function_call` in the input that names a namespace gets the name that the model saw, so the prompt holds what the model wrote.
   - `web_search` and `web_search_preview`: left out. The server cannot search the web, and Codex sends the tool in every request.
   - Every other type (`custom`, `file_search`, `local_shell` and more) gets 400. Two functions outside namespaces with one name get 400.
5. The settings: `max_output_tokens`, `temperature`, `top_p`, `stream`, and `reasoning.effort` with the efforts of ADR-089. `tool_choice` is `auto`, `none` or `{"type": "function", "name": ...}`, with the rules of ADR-089, and `required` gets 400. These get 400 with a message that names the field: `previous_response_id`, `conversation`, `background: true`, `prompt`, a `text.format` other than text, and `top_logprobs` above 0. The server ignores the fields that change nothing here, for example `store`, `parallel_tool_calls`, `prompt_cache_key`, `metadata`, `client_metadata` and `text.verbosity`. `include` matters only as item 3 says.
6. The stream, with `stream: true`. Each event is an `event:` line and a `data:` line, with `type` and a `sequence_number` from 0:
   - `response.created` and `response.in_progress`, at the job's start or at the first keep-alive, whichever comes first.
   - A reasoning item: `response.output_item.added`, `response.reasoning_text.delta` events, `response.reasoning_text.done` and `response.output_item.done`.
   - A message item: `response.output_item.added`, `response.content_part.added`, `response.output_text.delta` events, `response.output_text.done`, `response.content_part.done` and `response.output_item.done`.
   - One `function_call` item for each call: `response.output_item.added`, one `response.function_call_arguments.delta` with the whole arguments, `response.function_call_arguments.done` and `response.output_item.done`.
   - `response.completed`, or `response.incomplete` with `incomplete_details.reason: "max_output_tokens"` at the token limit.
   - An error after the start: `response.failed` with `error.type`, `error.code` and `error.message`. A cancelled request (499) gets the code `invalid_prompt`, which Codex shows without a retry, so a cancel through `POST /macinfer/v1/cancel` stays a cancel. An overload (529, for example an unload) gets `server_is_overloaded`. Every other error has its type as the code.
   - While the job waits and while the model reads, `response.in_progress` again at least every 10 s, so Codex's idle timer starts over.
7. The ids: the response is `resp_` with the digits of the engine's message id. An item is `rs_`, `msg_` or `fc_`, the digits and its output index. A call's `call_id` is the one of ADR-089: `call_`, the digits and the call's number. The answer memory then finds the answer by the ids of its calls.
8. The response object has the fields of the API, for example `id`, `object: "response"`, `created_at`, `status`, `error`, `incomplete_details`, `model` and `output`. It repeats the request's `tool_choice`, `parallel_tool_calls`, `max_output_tokens`, `temperature`, `top_p` and `reasoning`, and it gets `usage` at the end. It leaves out `instructions` and `tools`. The client has them, and the tools of Codex add about 40 KB to every event. `usage.input_tokens` counts the tokens that the model reads plus the reused ones, and `input_tokens_details.cached_tokens` the reused ones, as OpenAI counts them. With `stream: false`, the route answers with this object.
9. Errors of the route have the OpenAI shape of ADR-089, also those of the checks before the routes.
10. `tools/openai_responses_check.py` checks a running server with the official `openai` SDK and its stream helper. It sends a request with `stream: false`, a streamed request, and both forms of `tool_choice`. It also runs a tool round with `store: false`, in which the output items go back.

## Alternatives Considered

- A proxy that turns the Responses API into Chat Completions, such as the ones that Codex users run for other servers. Every user then runs one more program. A proxy also cannot give the model's reasoning back to the prompt.
- Stored responses, so that `previous_response_id` works. Codex sends `store: false` and the whole conversation. A store adds state that a restart loses, for no client that needs it now.
- The reasoning in `content` alone. When Codex sends the item back, it drops a `reasoning_text` part. The exact reasoning then never comes back.
- The reasoning in `encrypted_content` without a prefix. Text from OpenAI's servers then goes into the prompt as reasoning.
- Every namespace tool by a joined name such as `agents__spawn_agent`. The model then sees long names for the usual case, in which no name clashes.
- A 400 for two tools with one name in two namespaces. Two MCP servers with a `search` tool each then stop every Codex request.
- A 400 for an image in a tool output, as for an image in a user message. The first `view_image` call then stops the session.
- `response.incomplete` with the reason `interrupted` for a cancel. Codex then takes the turn as not ended and can send the next request at once.
- `web_search` refused with 400. Codex sends it in every request, so no Codex request works.
- Comment lines as the keep-alive, as on the other routes. Codex skips them, and a long prompt read of DeepSeek-V4 can pass the idle timeout of 300 s.
- The whole tools in every response object, as OpenAI writes them. They add about 40 KB to each event, and Codex asks OpenAI to leave them out with its `x-codex-exclude: tools` header.

## Consequences

The runs used the M5 Pro (24 GB) on 2026-12-05, with macOS 27.2.1, Xcode 27.3 beta 2 (27C5035i) and the release build. The server ran Inkling-2-Mini with its automatic expert cache (9.46 GB, 60% of the experts) and 65,536 positions. Codex 0.174.0 used the configuration of `docs/coding-agents.md`, with no effort, so Inkling-2-Mini thought at `high`.

Codex fixed a bug in a small Python file. The task was "stats.py prints the wrong mean of [2, 4, 6]. Fix the bug, then run the file to check that it prints 4.0." Codex read the file, removed the bug, ran the file, saw `4.0` and answered. The whole run took 31.7 s, in three turns:

| Turn | Prompt tokens | Reused | First event of the answer | Whole turn |
| --- | --- | --- | --- | --- |
| 1: reads the file | 11,629 | 0 | 17.09 s | 19.58 s |
| 2: fixes and runs it | 11,781 | 11,686 | 0.78 s | 8.69 s |
| 3: the answer | 12,016 | 11,968 | 0.64 s | 2.84 s |

- Turns 2 and 3 read only the end of the answer before them and the new items: 95 and 48 tokens.
- A one-word answer ("Reply with one word: hi") with an empty slot folder took 17.9 s for 10,971 prompt tokens.
- Each call came back to Codex as a `function_call` of its `exec_command` tool, and Codex ran it in its sandbox.
- The first Codex run on this Mac took 118.5 s, and Codex reconnected once. The run with an empty slot folder and the task run did not reconnect. The cause is not known. At that time, another process on this Mac started a second model.

The official `openai` SDK (`tools/openai_responses_check.py`, `reasoning.effort: "low"`, `max_output_tokens: 1024`) passed every check:

| Request | Prompt tokens | Reused | First token | Whole answer |
| --- | --- | --- | --- | --- |
| `stream: false`, the capital of France | | | | 2.43 s |
| Streamed, count to 5 | 28 | 0 | 0.48 s | 3.91 s |
| Tool round: the call | 136 | 0 | 1.21 s | 3.84 s |
| Tool round: the result | 228 | 199 | 0.49 s | 1.93 s |
| `tool_choice` names `get_weather` | 129 | 0 | 1.28 s | 4.05 s |
| `tool_choice: "none"` | 139 | 0 | 1.58 s | 4.59 s |

- The SDK's stream helper rebuilt each response from the events. The second turn of the tool round read 29 tokens, as on the Chat Completions route (ADR-089).
- Decode speed is the same on both routes, and no engine code changed. Three answers of 256 tokens with temperature 0 in one server ran at 16.82, 16.97 and 16.94 tokens/s on `/v1/messages`, and at 16.87, 16.96 and 16.26 tokens/s on `/v1/responses`.
- A new Codex session reads its whole prompt: about 17 s with Inkling-2-Mini. Codex's instructions (16,979 characters) come first, before the working folder and the sandbox rules. A checkpoint after them, as ADR-085 keeps one after the system prompt of Claude Code, can cut that wait. A later ADR can decide it.

- Tests with the scripted model cover both models. They test the request reader and its refusals, and the event writer against a strict reader of the stream rules (`tests/server/response_checker.hpp`). They also test the same prompt through both OpenAI APIs, and the route over HTTP. With DeepSeek-V4's tokenizer, a tool round reused the answer's own tokens with the reasoning in `encrypted_content` and without it: the second turn read only the end of the answer and the new items.
- DeepSeek-V4-Flash did not run on real weights. Its weights are not on this Mac.
- An earlier answer that a client sends a second time, from the same point, reuses no tokens. This holds on every route: the engine keeps a checkpoint at the end of the last answer, not before it. Codex sends each turn once, so it does not meet this case. A later ADR can keep a checkpoint before the answer.
- Not done: stored responses and `previous_response_id`, `GET /v1/responses/{id}`, remote compaction, custom (freeform) tools, images that the model reads, `tool_choice: "required"`, JSON output, reasoning summaries, and a count of reasoning tokens in `output_tokens_details`. The M1 Pro was not measured.

## Amended on 2026-12-13: tool_choice required with one tool

`tool_choice: "required"` with exactly one function tool is now the named call of that tool, as on Chat Completions ([ADR-089](ADR-089-serve-openai-chat-completions.md#amended-on-2026-12-13-tool_choice-required-with-one-tool)). The response object repeats `"required"`. With no tool or with several tools it still gets 400.
