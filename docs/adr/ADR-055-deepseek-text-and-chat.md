# ADR-055: DeepSeek-V4 from text to text, and `macinfer chat`

Date: 2026-11-23
Status: Accepted

## Context

DeepSeek-V4-Flash ran only from stored token IDs: `bench_v4_decode` and the tests fed it the IDs of fixtures. `macinfer generate` ran only gpt-oss. So there was no way to ask DeepSeek a question and read its answer. The owner wants to use the engine for real work. That needs DeepSeek's tokenizer, its chat format, a parser for its output, and a conversation of many turns.

DeepSeek's `tokenizer.json` differs from gpt-oss's in five points:

- The normalizer is an empty Sequence, not null.
- Three Split patterns run one after the other: numbers of 1 to 3 digits, runs of Chinese and Japanese characters, then a pattern like gpt-oss's.
- Of its 1,283 added tokens, 1,230 are special and 53 are not, for example `<think>`, `</think>`, `<｜User｜>` and `<｜Assistant｜>`. Most start with `<｜`, a full-width bar, not with `<|`.
- Three vocabulary entries are also added tokens, such as `<｜begin▁of▁sentence｜>` with ID 0. They are not in the byte-to-unicode form.
- It has no `ignore_merges`, so every piece runs the BPE merges.

The chat format is Python code, `encode_messages()` in `encoding/encoding_dsv4.py` of the model folder, not a Jinja template. It has a chat mode and a thinking mode, three reasoning efforts, and `drop_thinking`, which removes the reasoning of earlier turns.

## Decision

1. The tokenizer loader accepts an empty Sequence normalizer and a chain of Split patterns. `PreSplitter` takes several patterns. Each later pattern cuts the pieces of the pattern before it one at a time, as Hugging Face's Sequence does. So a lookahead stops at the end of the piece. The loader skips vocabulary entries that are also added tokens. Only tokens that `tokenizer.json` marks special are special, so `decode()` with `skip_special` keeps `<think>`, as `skip_special_tokens` does.
2. `encode()` finds added tokens by the start that all of them share, `<|` for gpt-oss. With no shared start, any first byte of an added token marks a position. At that position, one hash lookup per token length, from the longest down, finds the longest added token.
3. `tokenizer/deepseek_chat.hpp` renders system, user and assistant messages as `encode_messages()` does: chat and thinking mode, the efforts low, high and max, and `drop_thinking`. Tools, tasks such as `<｜action｜>`, the developer role and `<｜latest_reminder｜>` are not implemented.
4. `tokenizer/deepseek_parser.hpp` reads the output: reasoning until `</think>`, then the answer until `<｜end▁of▁sentence｜>`. Bytes that the decoder held back at `</think>` stay in the reasoning.
5. `deepseek_v4::open_runner()` gives the generate loop a model step around `GpuRunner::prompt()`, as the gpt-oss runner does, and a reset.
6. `generate/conversation.hpp` keeps the model's state between turns, so a turn feeds only its new tokens:
   - The conversation keeps the reasoning of every turn (`drop_thinking` off). Then the format only grows at its end.
   - A turn renders the conversation before and after the new user message. The new text is the difference, and it starts with `<｜User｜>`, an added token. So its tokens are the same as at the end of the whole prompt.
   - The model's own tokens stay as it wrote them.
   - The end token of a turn comes out of the sampler, and the next turn feeds it first.
   - When a turn stops at the token limit or at Ctrl-C, it gets the end token. If its reasoning is still open, `</think>` comes first.
7. The CLI picks the model from `model_type` in `config.json`. For DeepSeek-V4:
   - `generate` runs one prompt.
   - The new `chat` command runs a conversation. libedit gives it line editing and history. Text with line breaks goes between two lines of `"""`. Ctrl-C stops an answer. The commands are `/reset`, `/stats`, `/help` and `/exit`.
   - `--effort none` is chat mode, the default. `low`, `high` and `max` are thinking mode.
   - `generate` holds 8,192 positions and writes up to 2,048 tokens by default. `chat` holds 16,384 positions and writes up to 4,096 tokens per turn.
   - `chat-prompt` prints the DeepSeek prompt.

## Alternatives Considered

- Feed the whole conversation each turn, with DeepSeek's default `drop_thinking`. Then each turn reads all earlier turns again. A prompt pass reads most experts: 256 tokens took 7.7 s in ADR-053, while a new turn of 11 tokens takes 1.8 s.
- Tokenize the whole conversation each turn and feed the tokens after the longest shared start, as llama.cpp's server does. The model can write a text with other tokens than the tokenizer gives the same text. Then the shared start ends early, and the model reads its own answer again. The text difference of decision 6 has no such case.
- Thinking mode by default. At about 7 tokens/s, 100 to 300 tokens of reasoning add 15 to 40 s to each answer. Chat mode answers at once, and `--effort` turns thinking on.
- Encode the text of the user's messages without added tokens, so that pasted text such as `<｜User｜>` stays text. Hugging Face's tokenizer and DeepSeek's encoding turn such text into the token, and the tests compare with them. Not done yet.
- A chat for gpt-oss. The owner chose DeepSeek first. The harmony format also drops the reasoning of earlier turns, so gpt-oss needs the same work.

## Consequences

The runs used the M5 Pro on 2026-11-23, with Xcode 27.3 beta 2 and the release build.

- The tokenizer matches Hugging Face on 10,000 strings, with the BPE merges by scan and by heap. The 13 chat cases, with DeepSeek's own test case 2, match `encode_messages()` character for character and token for token.
- The gpt-oss tokenizer keeps its speed and its checksums. `bench_tokenizer`, encode in MB/s, two runs each:

| Text set | Before | After |
| --- | --- | --- |
| code | 76.5 / 76.4 | 75.9 / 75.8 |
| prose | 91.1 / 92.3 | 91.6 / 91.0 |
| mixed | 39.3 / 39.5 | 39.4 / 39.5 |

- DeepSeek's tokenizer encodes code at 46.3 MB/s, prose at 53.7 MB/s and the mixed cases at 38.3 MB/s. It runs the merges on every piece. A prompt of 16,000 tokens, about 64 KB, takes under 2 ms.
- `macinfer chat` with the automatic cache and greedy answers: the first question, 16 tokens, read in 3.2 s, and the answer was "Paris". Each later turn read only its 11 new tokens, in 1.8 to 1.9 s. The answers came at 5.8 to 6.2 tokens/s, from a cache that started empty. In thinking mode, "What is 17 * 23?" gave 38 tokens of reasoning and answer at 6.2 tokens/s, and the answer 391.
- 16,384 positions take 0.1 GB more than 8,192: the automatic cache holds 8.88 GB instead of 8.98 GB.
- The first `generate` run after the build took 13.6 s for the same 16-token prompt. Later runs took 3.2 s. The cause is not known yet.
- Tests: `DeepseekTokenizer` and `DeepseekShaped*` cover the tokenizer, the format and the parser. `ConversationTest` covers the turns with a scripted model. `DeepseekV4Chat` runs the real model in the release build: "Paris", then "Rome" in a turn that reads only its own tokens, and 391 in thinking mode.
- Text in a user message that is the text of an added token becomes that token. A conversation longer than `--context` fails, and `/reset` starts a new one.
- The M1 Pro was not measured.
