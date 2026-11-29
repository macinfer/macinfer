# ADR-077: `macinfer serve` for Inkling-2-Mini

Date: 2026-11-28
Status: Accepted

## Context

`macinfer serve` (ADR-062) answers the Anthropic Messages API for DeepSeek-V4, and it reuses the start of each prompt (ADR-061). The owner wants DeepSeek Harness (dsh) and the aistudio app to use Inkling-2-Mini too. On the M5 Pro, Inkling-2-Mini decodes 24 to 29 tokens/s with the automatic cache (ADR-076), and DeepSeek-V4 about 8.5.

Four facts shaped the work:

- The server was tied to DeepSeek-V4 in four places: the request mapping, the answer memory, the engine, and the model host with its routes. The owner's rule of 2026-11-27 keeps Inkling's work out of DeepSeek's code, and duplicated code is fine.
- Inkling's chat format (ADR-070) had no tools, and its runner had no state copies.
- Inkling's state is large. A copy of the rolling state holds 40 window rings of 8 MiB and the convolution states: 339.4 MB, against 22.4 MiB for DeepSeek-V4. The 8 global runs write 64 KiB per position, against 13.4 KiB.
- The template of Inkling-2-Mini (`chat_template.jinja`) writes tools, calls and results in its own form. The tools come first, in a system message with their specs as JSON. A call is a model message with the tool's name and `{"name", "args"}`. A result is a tool message with the tool's name.

The owner chose three things on 2026-11-28: a copy of the server for Inkling, the full reuse of ADR-061, and a default context of 32,768 positions.

## Decision

1. `tokenizer/inkling2_chat` renders tools, calls and results as the template does. It writes the JSON as the template's `tojson` filter does: no spaces, every key of a spec sorted, and only the top-level keys of a call's arguments sorted. `render_inkling2_turns()` also gives the pieces of each assistant turn, from its first `<|message_model|>` to the end token. The prompt has no generation prompt, so those pieces are exactly what the model wrote.
2. `Inkling2Parser` gives a call at its `<|end_message|>`. A call that is not `{"name", "args": {...}}`, or that the output stops inside, gives no call and is marked malformed. The parser also stops at a client's stop sequences, in the answer only.
3. The GPU runner saves and restores its state, as the DeepSeek-V4 runner does:
   - The rolling state: each window run's ring and keys, and the convolution states of every run.
   - The entries: the rows of the global caches.
   - A row after the position can hold any finite value. The tiled attention of a prompt pass reads some of those rows with a weight of 0 (ADR-075), and 0 times a NaN is NaN.
4. `src/server/inkling2/` holds the copy of the server, in the namespace `server::inkling2`: the request mapping, the answer memory, the engine, the model host, the routes and `serve()`. It uses the event writer, the answer keys, the status board and the channel of `src/server/` as they are. The API and the control API are the same, so a client talks to both servers.
5. The request mapping:
   - The effort is `high` by default, or the name in `output_config.effort`. A request with thinking disabled gets `none`. Inkling-2-Mini reasons at every effort (ADR-070).
   - An image or another unknown block becomes the user text "[Unsupported type]".
   - `POST /macinfer/v1/model` refuses a cache bonus other than 0, because Inkling-2-Mini has no cache-aware routing.
6. An answer's body in the answer memory is the model's whole turn. A turn that stops early gets the tokens that close it in the template's form. The JSON of a call goes to no client as text, and the call goes out as a `tool_use` block.
7. `macinfer serve <folder>` starts the Inkling server for an Inkling-2-Mini folder. One server runs one model family: without a folder, the server is DeepSeek-V4's. The defaults are 32,768 positions, with 2 GiB of global caches. The server keeps 3 checkpoints, up to 2 GB for a parked conversation, and 8 GB of slots in a folder of their own.
8. The automatic expert cache of the server leaves free the RAM of the server's copies: 4 copies of the rolling state (3 checkpoints and one more while a conversation goes aside) and the 2 GB of the parked conversation. That is about 3.5 GB. `GpuRunnerOptions::rolling_copies` and `host_bytes` hold them. `chat` and `generate` keep the whole automatic cache.

## Alternatives Considered

- One server with a seam for the model's format. One process then loads either family. But it changes DeepSeek's server code, against the owner's rule, and DeepSeek's server needs its checks again.
- Reuse only a prompt that goes on after the held tokens, as `chat` does. A retry, a title request or a changed tool result then reads the whole prompt again: about 21 s for dsh's first prompt.
- 65,536 positions by default, as DeepSeek-V4's server has. The global caches then take 4 GiB, and the automatic cache holds about 2 GB less.
- The whole automatic cache in the server. It is the fastest choice while RAM is free. But in a long session the server's copies pushed the Mac into swap (see below).
- A memory watch that also observes prompt passes. Today it observes only decode tokens, so the cache cannot give memory back during a long read. It is a larger change of the runner, and it acts only after the swap starts. It is left open.
- Zeros in the rows after the position at each restore, instead of the rule of finite values. A restore then writes 64 KiB for each position up to the context's end, for no gain.

## Consequences

The runs used the M5 Pro on 2026-11-28, with Xcode 27.3 beta 2 and the release build. The prompts had a system text and 10 tools, with greedy answers of at most 200 tokens at effort low.

- Reuse works at every size:
  - A fresh read took 13.2 s for 7,138 tokens and 21.1 s for 11,758 tokens.
  - A retry got its first token after 0.2 to 0.4 s, and a turn with a tool result after 0.5 to 0.7 s.
  - A title request parked the conversation, and the conversation came back with its first token after 0.7 to 4.7 s.
  - After a restart, a conversation of 31,190 tokens came back from its slot with its first token after 1.0 s. The stop took 3 to 9 s and wrote 2.9 to 4.4 GB of slots.
- Decode slows down with the depth of the context. With a fixed 8 GB cache it went from 12.7 tokens/s at 11.8K positions to 8.3 at 31.2K, so a token took 42 ms longer. The global attention reads 64 KiB per position, so a token at 31.2K reads about 1.3 GB more than at 11.8K. At the M5 Pro's 307 GB/s that takes about 4 ms. So most of the 42 ms goes elsewhere, probably to the decode attention kernel of the global layers. A profile must show it before a kernel change, which needs the owner's OK.
- A piece of about 3,000 tokens took 5.5 to 7.0 s at every depth, so the prompt passes keep their speed.
- The whole automatic cache holds 12.1 GB at 32K. With it, the step at 31.2K took 160 s instead of 7 s, and decode fell to 4.7 tokens/s. macOS had 6.8 GB of swap in use, and a test run of another project was active. With the room of decision 8, the automatic cache holds 8.63 GB (55% of the experts). Then the step at 31.2K took 6.8 s, and decode ran at 8.7 tokens/s. A test run of another project was active again during two steps, and those steps waited for swap: one piece of 3,112 tokens took 23.7 s.
- A dsh session through the server on port 8740, with 65,536 positions and a fixed 8 GB cache, gave no error in 4 requests:
  - dsh's first prompt has 14,709 Inkling tokens, against about 8,700 for DeepSeek-V4. Its tool specs alone take about 40,500 characters. The server read it in 21 s.
  - The next turn reused 14,903 tokens, read 172 and started its answer after about 1 s.
  - A turn 5 minutes later reused 15,395 tokens and read 9, but started its answer only after about 6 s. The cause is not known yet.
  - The model called dsh's `web_search` tool with valid JSON.
  - Asked which model it was, the model said "deepseek-v4-flash": dsh's system prompt names the model of the route, and the template of Inkling-2-Mini has no system message of its own. A dsh model entry for Inkling-2-Mini fixes it.
- Tests:
  - 6 new transformers cases of the template match character for character and token for token, 28 in all.
  - A restored state gives the bits of a straight run: 27 cases on the small model, and 3 on real weights with finite noise after the position. Conversations through `PrefixState` come back with the same bits, from RAM and from the SSD. A copy without the rings, or without the convolution states, fails these tests.
  - The server's tests are copies of DeepSeek's, with a scripted model and Inkling's tokenizer, and every stream passes dsh's rules.
- Open items:
  - A memory watch that also observes prompt passes.
  - A faster decode attention at depth.
  - A dsh model entry for Inkling-2-Mini.
  - The slow first token after a pause.
  - The M1 Pro was not measured.
