# ADR-089: `macinfer serve` answers the OpenAI Chat Completions API

Date: 2026-12-05
Status: Accepted

## Context

`macinfer serve` answers only the Anthropic Messages API (ADR-062, ADR-077). Many tools speak only the OpenAI Chat Completions API (`POST /v1/chat/completions`), so they cannot use a local MacInfer model. ADR-062 left this route for later, on the same engine.

Five facts shaped the work:

- An OpenAI request has one list of messages with the roles `system`, `developer`, `user`, `assistant` and `tool`. An assistant message carries its calls in `tool_calls`, with the arguments as a JSON string. Each tool result is a message of its own, with the `tool_call_id` of its call. The API has no field for the reasoning of a model. The DeepSeek API returns it in `reasoning_content`.
- Most OpenAI clients send an earlier answer back without its `reasoning_content`. The prompt then differs from the tokens that the model wrote: Inkling-2-Mini's turn loses its thinking message, and DeepSeek-V4's turn loses the reasoning before `</think>`. The answer memory of ADR-062 finds the model's own tokens only by the exact content, reasoning included. So the second turn of an OpenAI client read the answer and everything after it again.
- The first test of the route with the `openai` SDK on Inkling-2-Mini showed a second fault, in both APIs. The engine sent the end of an answer before it kept the answer's tokens in the memory, and before it copied the 172 MB checkpoint of the answer's end. A client that sends its next request at once got there first. A tool round with an instant result reused 136 of 196 prompt tokens and read the model's 59-token answer again. With a wait of 1 s before the second request, it reused 197 of 225. Coding agents run a tool between the two requests, which usually hides the fault.
- `GET /v1/models` answers in the shape of Anthropic's list of models. The OpenAI SDK reads `object`, `id`, `created` and `owned_by` of each model.
- The checks of ADR-062 apply to every route: the server listens on 127.0.0.1, refuses an `Origin` header and a `Host` that is not local, and accepts the key of `--api-key-file` as `x-api-key` or as `Authorization: Bearer`. The OpenAI SDK sends the key as a Bearer token.

## Decision

1. Both servers answer `POST /v1/chat/completions`. `server/openai.hpp` reads the request and writes the answer, and knows no model. `server/chat_completions.hpp` maps a request to the `MessagesRequest` of DeepSeek-V4, and `server/inkling2/chat_completions.hpp` to the one of Inkling-2-Mini. The two models stay apart, as in ADR-077. The route then uses the prompt tokens, the answer memory, the engine, the queue and the keep-alive lines of `/v1/messages`. A conversation that comes through either API gives the same prompt.
2. The messages:
   - `system` and `developer`: DeepSeek-V4 joins their texts into the system prompt, with blank lines, as for the system messages of ADR-083. Inkling-2-Mini keeps each one in its place.
   - `user` and `tool`: text blocks and tool results of a user turn. Turns in a row become one, as `merge_tool_messages()` of `encoding_dsv4.py` merges them. A tool result needs its `tool_call_id`.
   - `assistant`: `content`, `tool_calls` and `reasoning_content` (or `reasoning`) when the client sends it back. Inkling-2-Mini needs arguments that are a JSON object, because its template writes them as one.
   - Content is a string or an array of text parts, which join with blank lines. An image, audio or file part gets 400.
   - `tools` with `type: "function"` give the same tool line (DeepSeek-V4) or spec (Inkling-2-Mini) as a tool of the Messages API. Another tool type gets 400.
3. The effort:

   | Request | DeepSeek-V4 | Inkling-2-Mini |
   | --- | --- | --- |
   | no `reasoning_effort`, no `thinking` | no thinking | `high` |
   | `reasoning_effort: "none"` | no thinking | `none` |
   | `minimal`, `low` | thinking, `low` | the effort of the same name |
   | `medium`, `high` | thinking, `high` | the effort of the same name |
   | `xhigh`, `max` | thinking, `max` | the effort of the same name |
   | `thinking: {"type": "enabled"}` | thinking, `low` unless an effort is named | no change |
   | `thinking: {"type": "disabled"}` | no thinking | `none` |

4. The settings: `max_completion_tokens`, else `max_tokens`, else the answer can run to the end of the context. `temperature`, `top_p`, `stop` (a string or an array), `seed`, `stream` and `stream_options.include_usage` work as in the API. A request without `seed` gets the server's seed plus the request's number, as `/v1/messages` does. These get 400 with a message that names the field: `n` other than 1, `logprobs` and `top_logprobs`, a `response_format` other than text, `audio` and audio `modalities`, the legacy `functions` and `function_call`, and `tool_choice: "required"`. Fields that change nothing here, such as `frequency_penalty`, `presence_penalty`, `logit_bias`, `user`, `metadata` and `parallel_tool_calls`, are accepted and ignored.
5. `tool_choice`:
   - `auto`, the default: the model decides.
   - `none`: the tools stay in the prompt, so the prompt keeps the start that the other requests share. If the model starts a call, the answer ends there with `finish_reason: "stop"`, and no part of the call reaches the client. The cut answer is not kept in the memory.
   - A named function: the engine writes the opening of the call, and the model writes the arguments. For DeepSeek-V4 the opening is `\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="NAME">\n`, right after `</think>`, or at once without thinking. For Inkling-2-Mini the model writes its thinking message first. When it then picks the content token of another message after `<|message_model|>`, the engine writes `NAME<|content_invoke_tool_json|>{"name":"NAME","args":` instead. When it ends its turn without a call, the engine writes `<|message_model|>` and the same tokens.
6. The answer: a `chat.completion` object, or `chat.completion.chunk` events with `stream: true`.
   - The id is `chatcmpl-` with the digits of the engine's message id. A call's id is `call_`, the same digits and the call's number, so the answer memory finds the answer by the ids of its calls.
   - `message.content` holds the text, or null for a turn of calls alone. `message.reasoning_content` holds the reasoning, as the DeepSeek API writes it. `tool_calls` hold each call with compact JSON arguments.
   - `finish_reason` is `stop` (an end of turn or a stop sequence), `length` (the token limit) or `tool_calls`.
   - `usage.prompt_tokens` counts the tokens that the model reads plus the tokens that it reuses, and `usage.prompt_tokens_details.cached_tokens` the reused ones, as OpenAI counts them.
   - The stream sends the role first, then `reasoning_content` and `content` deltas, one delta per call with its `index`, `id`, name and whole arguments, and a chunk with the `finish_reason`. With `include_usage`, every chunk has `"usage": null`, and a last chunk with no choices carries the usage. `data: [DONE]` ends the stream. While the job waits and while the model reads, the stream sends comment lines at least every 10 s. An error after the start goes out as a data line with an `error` object, then `data: [DONE]`.
7. Errors of the route have the OpenAI shape: `{"error": {"message", "type", "param", "code"}}`, with the HTTP statuses of `/v1/messages` (400, 401, 403, 499, 503 and 529). The checks before the routes answer this route in this shape too. The OpenAI SDK retries 529 as it retries every status of 500 and more.
8. An answer that a client sends back without its reasoning still finds the model's own tokens. The answer memory also keeps the answer's text and calls without the reasoning, and a hash (64-bit FNV-1a) of the prompt that the model answered. `prompt_tokens()` now makes the tokens from the first message to the last, so it knows the tokens before each answer. When the exact lookup misses, a Chat Completions request takes an answer with the same text and calls whose prompt hash is the hash of the tokens before it. The hash pins the place: the model wrote that answer right there. The Messages API keeps the exact rule.
9. Both engines, for both APIs, keep an answer in the memory before its end goes out. The checkpoint at the answer's end follows the end: the next job waits for this one anyway.
10. `GET /v1/models` gives one body with the fields of both APIs, so each SDK reads it as its own:

    | Field | Anthropic | OpenAI |
    | --- | --- | --- |
    | `object: "list"` | | yes |
    | `data[].type: "model"`, `id`, `display_name`, `created_at` (RFC 3339) | yes | `id` |
    | `data[].object: "model"`, `created` (Unix seconds), `owned_by: "macinfer"` | | yes |
    | `has_more`, `first_id`, `last_id` | yes | |

    `created` and `created_at` give the time when the load of the model ended. The status gives it to the route as `loaded_at`.
11. `tools/openai_check.py` checks a running server with the official `openai` SDK through `uv run`: a request with `stream: false`, a streamed request, a tool round in which the answer goes back without `reasoning_content`, and both forms of `tool_choice`.

## Alternatives Considered

- A proxy such as LiteLLM in front of `/v1/messages`. Every user then runs one more program. A proxy also cannot put the model's own tokens of an answer back into the prompt.
- The reasoning in `content`, between `<think>` tags. Clients then show it as the answer, and send it back as answer text.
- Only the field `reasoning` of newer servers on the way out. More clients read `reasoning_content` of the DeepSeek API. The server reads both on the way in.
- `tool_choice: "none"` by a prompt without the tools. The start of the prompt then changes, and the request reads the whole prompt again: about 20 s with Inkling-2-Mini and more than a minute with DeepSeek-V4 for the prompt of a coding agent. A ban on the call's first token was the other option, but the model then writes broken text where the call was.
- `tool_choice: "required"`. For DeepSeek-V4 the engine can write the opening up to `name="`, and the model then picks the name. For Inkling-2-Mini the name is free text before a content token, so no single token marks a call. The route refuses it for both models, so that both follow one rule.
- An answer found by its text alone, without the prompt hash. A short answer such as "OK." then brings the reasoning of another conversation into the prompt.
- A model list in two shapes, chosen by the `anthropic-version` header, or a second route. A client that sends no such header gets the wrong shape, and each SDK asks `{base URL}/models`, so a second route has no client.
- The Finished update first, then the answer memory, as before. The fault of the context then stays for every client that sends its next request at once.

## Consequences

The runs used the M5 Pro (24 GB) on 2026-12-04 and 2026-12-05, with macOS 27.2.1, Xcode 27.3 beta 2 (27C5035i) and the release build. The server ran Inkling-2-Mini with its automatic expert cache (9.46 GB, 60% of the experts) and 65,536 positions. The client was `tools/openai_check.py` with `openai` 3.63.0, `reasoning_effort: "low"` and `max_tokens: 1024`. The tool round used one tool, `get_weather`. The long prompt put `docs/design.md`, ADR-061 and ADR-062 (48,068 characters) into the system message.

| Request | Prompt tokens | Reused | First token | Whole answer |
| --- | --- | --- | --- | --- |
| `stream: false`, the capital of France | 25 | 0 | | 2.75 s |
| Streamed, count to 5 | 28 | 0 | 0.51 s | 3.17 s |
| Tool round, short prompt: the call | 136 | 0 | 1.28 s | 3.70 s |
| Tool round, short prompt: the result | 225 | 196 | 0.46 s | 1.73 s |
| Tool round, long prompt: the call | 14,545 | 0 | 20.59 s | 23.18 s |
| Tool round, long prompt: the result | 14,629 | 14,600 | 0.59 s | 1.69 s |

- Every answer passed the SDK: the call of `get_weather` had JSON arguments, the answer to the result named the temperature, and the stream helper `client.chat.completions.stream()` built the call of another streamed request. `n: 2` raised `BadRequestError` and a wrong key raised `AuthenticationError`, each with the server's message.
- The second turn of the tool round read only the end token of the answer and the tool result: 29 tokens. Before decision 9 it read the whole answer again.
- With `tool_choice` naming `get_weather`, the model called it on the message "Hello!", with valid JSON arguments. With `tool_choice: "none"`, it answered "Yes." and wrote no call.
- Decode speed did not change. Three greedy answers of 256 tokens on `/v1/messages`, with thinking off: 26.29, 26.43 and 25.89 tokens/s before the change, 26.44, 26.09 and 25.86 after. The same answers on `/v1/chat/completions` ran at 26.05, 25.83 and 25.39 tokens/s.
- DeepSeek-V4-Flash did not run on real weights. Its weights left this Mac during the work, to free space for another model. Its route has the same tests with the scripted model and DeepSeek-V4's tokenizer, and a test that renders one conversation through both APIs to the same prompt.
- Tests with the scripted model, for both models: the request reader and its refusals, the chunk writer against a strict reader of the OpenAI stream rules (`tests/server/chunk_checker.hpp`), the same prompt through both APIs, the reuse of an answer sent back without its reasoning, the answer memory at the moment of the end, both forms of `tool_choice`, and the route over HTTP with its errors and the model list.
- Not done: `tool_choice: "required"`, JSON output (`response_format`), `logprobs`, `n` above 1, images, a count of reasoning tokens in `completion_tokens_details`, `GET /v1/models/{id}`, and the OpenAI Responses API (`/v1/responses`), which newer OpenAI tools use. The M1 Pro was not measured.

## Amended on 2026-12-13: tool_choice required with one tool

`tool_choice: "required"` with exactly one function tool is now the named call of that tool. The engine writes its opening as for a named function. The safety reviewer of fx 0.0.20 sends such a request, and fx holds the action unless the answer is one call of that tool. With no tool or with several tools, `required` still gets 400, for the reason in Alternatives Considered.

The Messages route now reads `tool_choice` too: `none`, a named tool, and `{"type": "any"}` with one tool. Before, it ignored `tool_choice`, so what it cannot force stays `auto`, and it refuses no request for its `tool_choice`. On the M5 Pro (24 GB) with macOS 27.2.1, Xcode 27.3 beta 2 (27C5035i), the release build and Qwen 4, the fx reviewer got one `permission_decision` call in 11.5 s, and fx ran the action. The change touches only the request parsers, so no speed benchmark ran.
