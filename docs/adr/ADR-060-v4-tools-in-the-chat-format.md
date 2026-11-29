# ADR-060: DeepSeek-V4 tools in the chat format, and tool calls out of the answer

Date: 2026-11-24
Status: Accepted

## Context

`macinfer serve` (ADR-062) runs DeepSeek-V4 for agent clients such as DeepSeek Harness (dsh). An agent sends tool schemas, the model calls tools, and the next request brings the tool results. ADR-055 rendered only system, user and assistant messages, and its parser knew only reasoning and answer text.

DeepSeek's reference is `encode_messages()` in `encoding/encoding_dsv4.py` of the model folder. The model learned from the text that this code writes, so the prompt must match it byte for byte. Four points make that harder than the text of ADR-055:

- The prompt holds JSON: each tool's schema, and each argument of a call that is not a string. Python's `json.dumps(ensure_ascii=False)` writes it with ", " and ": " as separators, in the key order of the source, with Python's float repr. nlohmann's `dump()` writes "," and ":" and sorts the keys.
- An agent puts files and command output into the prompt. Such text can hold the characters of an added token, for example `<｜User｜>`. The reference's tokenizer makes a real token of that text, so a tool result can close the user turn and start a fake one.
- The model calls tools in a DSML block at the end of its answer. The block arrives over many tokens and starts with the text "\n\n<", which is also normal answer text.
- A client can name stop sequences, which also arrive over several tokens.

## Decision

1. `tokenizer/python_json.hpp` writes JSON as Python's `json.dumps(value, ensure_ascii=False)` does, from an `nlohmann::ordered_json`: the separators, the key order and the float repr. Only the quote, the backslash and the control characters below U+0020 are escaped.
2. `ChatMessage` gains tools (on the system message), tool calls (on an assistant message) and content blocks with tool results (on a user message). `render_deepseek_v4()` writes them as `encode_messages()` does:
   - A "## Tools" section after the system text, with one JSON line per tool.
   - A DSML block after the answer text for the calls. A string argument goes in as it is, and any other argument as JSON.
   - `<tool_result>` blocks in the next user turn, in the order of the calls, also when the client sends them in another order.
   - When any message has tools, every turn keeps its reasoning, as `encode_messages()` decides. So the conversation only grows at its end.
3. Only the template makes added tokens. `render_deepseek_v4_pieces()` returns the prompt as pieces, and each piece is an added token that the template wrote or a run of text. `encode_prompt()` makes a token of each added token, and encodes each run of text as one string with added tokens off. For text that holds no added-token text, the ids are the same as the reference's.
4. `DeepseekParseOptions::tool_calls` turns on the DSML block. The parser holds back the end of the answer while it can still start "\n\n<｜DSML｜tool_calls". The ｜DSML｜ token decides fast. The parser keeps the block's text and reads the calls at the end token, with the rules of `parse_tool_calls()` and `decode_dsml_to_arguments()`. These rules include the `$` of the reference's regexes before a final newline.
5. A call's arguments must be a JSON object, because a client needs one. A block that breaks the rules, or that the output stops inside, goes out as answer text, as the model wrote it.
6. `DeepseekParseOptions::stop_sequences` ends the answer before the first full stop sequence, with the same hold-back. Stop sequences apply to the answer only, not to the reasoning, as in Anthropic's API.
7. `macinfer chat` keeps both options off. Its history must hold each answer as the model wrote it, DSML text included.

## Alternatives Considered

- Encode the whole prompt string, as the reference does. Then text from a file or a command can start a fake turn. Decision 3 gives the same ids for all other text, and the tests compare both paths.
- Write the JSON with nlohmann's `dump()`. The prompt then differs from the reference in every tool schema, and the model sees a format that it did not learn.
- Stream a call's arguments while the model writes them. That needs a DSML parser that works on part of a block. A block holds a few dozen tokens, so the client waits less than a second for the whole call.
- Fail the request when a block breaks the rules. The client then loses the whole answer, and a retry gives the same block. As text, the answer reaches the client and its agent can react.

## Consequences

- All 18 cases of `chat_cases.jsonl` match `encode_messages()` in text and in ids, through `encode()` and through `encode_prompt()`. Five have tools: DeepSeek's own case 1, results out of call order, thinking mode, an empty system message, and arguments of every JSON type.
- A test puts `<｜User｜>`, ｜DSML｜ and an end token into client text. The prompt keeps one `<｜User｜>` token, the template's.
- `parse_cases.jsonl` holds 15 completions that DeepSeek's `parse_message_from_completion_text()` read. The parser, fed token by token, gives the same reasoning, answer and 10 calls, with the arguments byte for byte. For the 5 blocks that break the rules, it gives no calls and the model's text.
- Not implemented: the developer role, `<｜latest_reminder｜>` and tasks such as `<｜action｜>`. dsh's append-only mode sends later system updates as `role: system` messages, which get 400 today.
- `macinfer chat` still encodes its prompt with added tokens on (ADR-055).
