# ADR-084: `macinfer serve` writes the tools that Claude Code loads with ToolSearch

Date: 2026-12-03
Status: Accepted

## Context

Claude Code 2.1.329 sends only a part of its tools in full. The other tools are deferred: their names come in a message, and the request holds a placeholder tool with `defer_loading`. The model loads a deferred tool with the ToolSearch tool.

A test on 2026-12-03 asked Claude Code to call CronList, a deferred tool, through a proxy that logged each request:

- The model called ToolSearch with the query "select:CronList".
- Claude Code answered with a tool result that holds only `{"type": "tool_reference", "tool_name": "CronList"}`. From the next request on, `tools` holds the definition of CronList with `defer_loading: true`.
- The description of ToolSearch tells the model what the result holds: a `<functions>` block with one `<function>{...}</function>` line for each tool, in the encoding of the tool list.
- Both servers left out every tool with `defer_loading`, and they wrote a `tool_reference` block as "[Unsupported tool_reference]". So the model never saw the parameters of CronList. It said that ToolSearch failed, tried 3 times, and stopped at the turn limit.

## Decision

1. Both request parsers keep each tool of the request by name, deferred tools too. Each tool has the encoding of the model's tool list. For DeepSeek-V4 that is a line of Python's JSON (`function_line()`). For Inkling-2-Mini it is the spec of the tools' message (`tokenizer::inkling2_tool_spec()`).
2. In a tool result, references in a row become one block: `<functions>`, one `<function>...</function>` line for each tool, and `</functions>`. A reference to a tool that the request does not hold becomes "[Unknown tool name]". A result without references gives the same text as before.
3. DeepSeek-V4 keeps a deferred tool out of the system prompt. The block in the tool result is enough, and the prompt still grows only at its end.
4. Inkling-2-Mini also adds each referenced deferred tool to the tools' message, in the order of `tools`. With the block alone, the model wrote in its reasoning that it meant to call CronList, but 4 of its calls named Bash. With the tool in the tools' message, it called CronList at once.
5. The tests `AnthropicRequest.WritesReferencedToolsWhereTheReferenceStands` and `Inkling2Request.WritesReferencedToolsWhereTheReferenceStands` check the text of the block, the unknown tool, and the tool list.

## Alternatives Considered

- Show every deferred tool in the tool list from the start. Claude Code sends only a placeholder for a tool that ToolSearch did not load, so the server does not have their definitions.
- For Inkling-2-Mini, a second tools' message at the place of the reference. The prompt then grows only at its end. But the template has no tools' message after the start. The renderer then needs a new form, which the model did not see in training. It was not tried.
- For DeepSeek-V4, the tool in the system prompt, as for Inkling-2-Mini. The model called the tool without it, and the change costs a full read of the prompt.

## Consequences

The runs used the M5 Pro (24 GB) on 2026-12-03, with macOS 27.2.1 and Xcode 27.3 beta 2. They used the release build and Claude Code 2.1.329 with an empty configuration folder. The task was "Call the CronList tool and report exactly what it returns", with the tools ToolSearch and CronList allowed.

| Model | Server | Result |
| --- | --- | --- |
| Inkling-2-Mini | ADR-083 only | 3 calls of ToolSearch, no call of CronList, stopped at the turn limit (89.7 s) |
| Inkling-2-Mini | Block in the tool result only | 4 calls of Bash, no call of CronList, stopped at the turn limit (47.6 s) |
| Inkling-2-Mini | This ADR | CronList called, the right answer, 3 turns, 50.1 s |
| DeepSeek-V4-Flash | This ADR | CronList called, the right answer, 3 turns, 252.3 s |

- With Inkling-2-Mini, each request that refers to a new deferred tool changes the tools' message at the start of the prompt and reads the whole prompt again (20.9 s in the CronList run). Later requests with the same tool set read only their new part. New conversations still started from the checkpoint of the system prompt (ADR-085).
- With DeepSeek-V4-Flash, a request where every tool uses `defer_loading` leaves the system prompt without the `## Tools` instructions. Claude Code always sends non-deferred core tools, so it does not hit this case.
- With DeepSeek-V4-Flash, the first request of the run took 233.6 s. The first request in ADR-083 took 93.2 s with the same configuration. Both came right after a server start, and the logs show no shrink of the cache. The cause is not known.
- A keyword query of ToolSearch gives references too, so it takes the same path.
