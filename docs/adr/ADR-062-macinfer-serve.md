# ADR-062: `macinfer serve`, the Anthropic Messages API and the control API

Date: 2026-11-24
Status: Accepted

## Context

The owner wants to use DeepSeek-V4-Flash for real agent work, through DeepSeek Harness (dsh), and through a native Mac app, aistudio, which is a separate project. Both need a local server. dsh has two routes for a custom model: Anthropic Messages and OpenAI Chat Completions.

Facts from the dsh source (commit 4b399c3) set the rules:

- dsh always streams. Each stream must follow strict rules: `message_start` with the usage first, only `text`, `thinking` and `tool_use` blocks, every block closed, a known stop reason, `message_stop` last. A stream that breaks a rule fails the agent step.
- dsh stops a stream after 300 s without data. It retries up to 5 times on 429, 5xx and timeouts, with waits of at most 10 s.
- dsh sends the whole conversation with every request, and a title request next to the first request of a session. It can run sub-agents with other prompts.
- dsh sends the model's earlier answers back as JSON: text, thinking blocks and `tool_use` blocks.

aistudio starts the server as a child process, shows what the model does, and frees the memory when the user does not use it. A new dsh session waits about a minute for its first token on the M5 Pro, and the user must see why.

## Decision

1. `macinfer serve [<model_dir>]` speaks the Anthropic Messages API on 127.0.0.1, port 8740 by default. cpp-httplib v0.65.0 (header-only, through FetchContent, TLS and compression off) parses HTTP, with a pool of 32 threads.
2. `server/anthropic.hpp` maps a request to the chat format of ADR-060, and the answer to events in the order that dsh expects:
   - A thinking block ends with a `signature_delta` that holds the message id. Tool ids hold it too.
   - An answer without blocks gets an empty text block, because dsh retries an empty answer.
   - `input_tokens` counts the prompt tokens that the model reads, and `cache_read_input_tokens` the tokens that it reuses (ADR-061). Both are known before `message_start`.
   - `max_tokens` is cut so that the answer ends before the context does. A prompt that does not fit gets 400 with "prompt is too long: N tokens > M maximum".
   - Fields that the server does not use, such as `metadata`, `cache_control` and `top_k`, are accepted and ignored. `stream: false` gets one JSON message.
3. One engine thread owns the model and Metal, and serves a queue in order. HTTP threads only parse, render, tokenize and stream. A full queue (32 jobs) gives 529. The engine reads the new part of a prompt in pieces of 2,048 tokens with the exact router, and asks between the pieces whether the client left. It decodes with the cache bonus of ADR-057, 0.32 by default.
4. While a job waits, its stream gets comment lines. While the model reads, it gets pings. A line goes out at least every 10 s in every phase. A failed write is how the server learns that a client left, and it then cancels the job.
5. `server/answers.hpp` keeps the model's own tokens of recent answers. A client's copy of an answer renders to other tokens, for example because the format writes a call's arguments again from their JSON. So `prompt_tokens()` puts the model's tokens back where the client's copy says the same, found by the id in the signature.
6. Access: a request with an `Origin` header gets 403, so a web page in a browser cannot use the server. So does a `Host` other than 127.0.0.1 or localhost with the port. With `--api-key-file`, a request needs the key in `x-api-key` or as a Bearer token, or it gets 401. The key comes from a file, because every user of the Mac can read process arguments.
7. Process: Ctrl-C and SIGTERM stop the server cleanly through a self-pipe, because a signal can reach any of the model's threads. SIGPIPE is ignored. With `--exit-with-stdin`, the server stops when its input ends, so a server that an app started does not outlive the app.
8. The control API under `/macinfer/v1/` serves the app (`server/control.hpp`, `server/status.hpp`):
   - `GET status`: one JSON object. It gives the state (`loading`, `ready`, `reading-prompt`, `generating`, `unloading` or `unloaded`), the model and the prompt pass of how many. It also gives tokens/s, the running request, the queue and the context used. Last come the expert cache with its hit rate, the routing, and the error of a failed load.
   - `GET events`: the same object as an event stream, at once and at each change. A slow reader gets the latest status and skips the steps between.
   - `POST cancel`: cancels the running request, or the one with the body's `message_id`. Its stream ends with an error of status 499.
   - `POST model`: loads a model folder, with optional `cache_gb`, `cache_bonus` and `context`. It answers 202, and the load runs on a thread of its own. Fields that it leaves out keep the values of the last load.
   - `DELETE model`: unloads the model and returns when the process has released its memory. The running and waiting requests get an error event, and the conversations go to the SSD slots first.
9. The server listens first and loads the model after that, so the app sees `loading`. The model folder is optional: without it, the server starts in `unloaded`. A request during a load waits for it, and a request with no model gets 503. A request handler holds a lease on the model while it makes its prompt tokens, and an unload waits for the leases.
10. Defaults: 65,536 positions of context (about 0.9 GB of entries on V4-Flash), the cache bonus of `chat`, and the checkpoints, parking and slots of ADR-061.

## Alternatives Considered

- OpenAI Chat Completions first. dsh's OpenAI route depends on an npm package outside its repository, and its Anthropic route is in the repository with all its stream rules. OpenAI Chat Completions can come later on the same engine.
- Answer 429 when the model is busy. dsh retries 5 times with waits of at most 10 s, then fails the step. One prompt can take a minute, so the server queues the request and keeps its stream alive.
- A larger HTTP framework, such as Boost.Beast. The server needs a few routes and streaming, and httplib is one header.
- Answer a cancel with 500. Clients retry a 5xx, which starts the cancelled request again. No client retries a 4xx. 499 is the status that nginx gives a request that ended before its answer.
- Load the model before the server listens, as the first version did. The app then sees no server for the whole load, and cannot tell a slow load from a crash.
- `PATCH /macinfer/v1/configuration` from aistudio's draft. `POST model` with new values does the same job: for example, a reload took 1.7 s on the M5 Pro.
- Keep a dropped model in memory until the last stream ends. An unload then waits for clients. Each stream needs only its job's channel, so an unload frees the model at once.

## Consequences

The runs used the M5 Pro on 2026-11-24, with Xcode 27.3 beta 2, the release build, 8.2 GB of expert cache and 65,536 positions.

- A tool request of 310 tokens made the model call bash with "ls -1 | wc -l" in 25.4 s. The next request with the tool result reused 359 tokens, read 13 and answered in 4.9 s. A thinking request streamed its reasoning with the signature, then "391". SIGINT and the end of stdin both stopped the server with exit code 0.
- The control API, with the exact router and greedy answers:
  - The status answered 0.1 s after the start, in `loading`, and the model was ready after 5.0 s.
  - A 5,022-token prompt showed the passes 1, 2 and 3 of 3, then the speed while the model generated.
  - A cancel ended the stream 0.15 s later.
  - `DELETE model` took 0.09 s, and macOS had the 16 GB back 0.23 s after it. `ps` does not show the Metal buffers, and `footprint -p <pid>` does.
  - A request during a load with `cache_gb` 6 waited for it, and reused the 5,045 tokens of its conversation from its SSD slot.
  - The server stopped 0.21 s after its stdin closed.
- The status costs nothing that a run can measure. Decode of one 200-token answer, 10 runs each: 6.11 tokens/s before the control API and 6.30 after, with the same text in all 20 runs. Single runs vary from 5.5 to 6.9 tokens/s.
- The tests use a scripted model, and every stream must pass dsh's rules. They cover tool rounds, reuse, retries, cancels, the queue, the stop, and every route of both APIs over HTTP.
- One model, one expert cache and one engine thread serve all clients. Two conversations that alternate cost a swap or a slot load (ADR-061), not a second model.
- Not done: dsh's append-only mode (`role: system` messages get 400), OpenAI Chat Completions, a `PATCH` of the configuration, and gpt-oss in `serve`. The M1 Pro was not measured.

## Amended on 2026-11-29: model discovery and capabilities

Context: since ADR-077, `serve` runs two model families, one in each server process. Apps such as aistudio and jharness kept their own lists of families, efforts and model folders, and such a list drifts from the server.

Decision:

1. `server/catalog.hpp` holds the one table of the families that `serve` runs: the id, whether the family thinks by default, the efforts, the default effort and the default context. `serve` reads its default `--context` from this table.

   | Family | Thinks by default | Efforts | Default effort | Default context |
   | --- | --- | --- | --- | --- |
   | `deepseek-v4` | no | low, high, max | low | 65,536 |
   | `inkling-2-mini` | yes | low, medium, high, max | high | 32,768 |

   The server of DeepSeek-V4 also accepts `medium` and reads it as `high`, so its list leaves `medium` out. The default effort applies to a request that turns thinking on and names no effort. `default_thinking` tells what a request gets when it says nothing about thinking: DeepSeek-V4 thinks only when a request turns thinking on, and Inkling-2-Mini thinks unless a request turns it off.
2. `model_family()` moved from the command line to `model/family.hpp`. `model_max_context()` gives the longest context of a folder's `config.json`, as the family's own config parser reads it: `max_position_embeddings`, or `text_config.model_max_length` for Inkling-2-Mini. `experts::is_repacked()` holds the repack check that both runners used. `macinfer models` calls all three, so it reports what `serve` and the runners do with a folder.
3. `macinfer models [--dir <models_dir>] [--json]` lists the families, and the model folders right inside `--dir`, or else inside `$MACINFER_MODELS_DIR`. A model folder is a folder or a link with a `config.json`. Hidden folders are left out. Each folder gets `id`, `name`, `path`, `family` (or null), `serve`, `repacked` and `max_context` (or null). A folder that `serve` runs also gets `default_thinking`, `efforts`, `default_effort` and `default_context`. Without a folder, the list of models is empty. A folder that does not exist gives exit code 1, and a bad option gives exit code 2.
4. The control API adds fields and one route, and keeps version 1:
   - `GET status`: the model object gets `family`, `default_thinking`, `efforts` and `default_effort`, and `max_context` when its `config.json` gives one. The model host reads it when the load starts.
   - `GET capabilities`: `server_version`, `control_api_version`, `active_family` and `supported_families`, with the same checks as `GET status`.
   - `GET /v1/models` lists the loaded model, with the folder's name as `id` and `display_name`, or an empty list. It always listed `deepseek-v4-flash` before. A model that still loads is not listed yet. A request can still name any model.

Alternatives considered:

- A list of families in each app. It drifts from the server.
- `medium` in the list of DeepSeek-V4. A picker would then show two names for one effort.
- Every subfolder of `--dir`. A folder without `config.json`, such as a download folder, is not a model.
- Control API version 2. An app of version 1 still works, because the changes only add fields and a route. No known client reads `GET /v1/models`: aistudio does not call it, and dsh asks no model list from a custom base URL.

Consequences:

- `macinfer models --dir models` on the M5 Pro lists `deepseek-v4-flash-0731` and `inkling-2-mini` as served and repacked, with a longest context of 1,048,576 each. It lists `gpt-oss-20b` as repacked but not served, with 131,072.
- Tests compare the table with both request parsers, scan test folders, run the `macinfer` program with and without `--dir` and `$MACINFER_MODELS_DIR`, and call the new routes over HTTP on both servers. The HTTP tests of an unloaded server need no tokenizer, so they also run without the model folders.
- `max_context` is the model's limit, not the server's. A load still uses `default_context` unless its request names a context, and the status gives the server's context as `context.window_tokens`.

## Amended on 2026-12-04: the folders on the SSD

[ADR-088](ADR-088-model-folders-on-the-ssd.md) adds `state`, `bytes`, `repo` and `commit` to each folder of `macinfer models`. In the table, the column `state` replaces `repacked`. The JSON field `repacked` stays.
