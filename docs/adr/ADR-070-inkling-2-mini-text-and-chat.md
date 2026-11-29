# ADR-070: Inkling-2-Mini from text to text, with `generate` and `chat`

Date: 2026-11-27
Status: Accepted

## Context

Inkling-2-Mini decodes on the GPU (ADR-069), but only from token IDs. The owner wants to use the models for real conversations, and step 2 of the GPU plan is text to text. That needs Inkling's tokenizer, its chat format, a parser for its output, and a conversation of many turns. The owner's rule applies: Inkling keeps its own code and does not change code that DeepSeek-V4 runs.

The model card ships `tokenizer.json` and the Jinja template `chat_template.jinja`. The tokenizer has the structure of gpt-oss's: no normalizer, one o200k split pattern followed by the byte-level step, BPE with `ignore_merges`, and 60 added tokens, all special. The template writes each message as a role token, a content token, the text and `<|end_message|>`. An assistant turn ends with `<|content_model_end_sampling|>`, the end token. A system message with the thinking effort comes before the first message that is not a system message. The prompt has no generation prompt: the model writes its own `<|message_model|>`.

## Decision

1. The shared tokenizer loader reads Inkling's `tokenizer.json` without a change.
2. `tokenizer/inkling2_chat.hpp` renders system, user and assistant messages as the template does. An assistant turn is its thinking message, its text message and the end token. The template leaves an empty text message out of a turn that has thinking. The effort is a name (none, minimal, low, medium, high, xhigh or max) or a number from 0 to 0.99. The prompt writes the number as Python writes a float. Tools, images and named messages are not implemented.
3. The renderer gives pieces, and `encode_inkling2_prompt()` makes added tokens only of the template's own pieces. So a pasted text that holds `<|message_user|>` stays text.
4. `tokenizer/inkling2_parser.hpp` reads the model's output. The content token of each message picks its part: `<|content_thinking|>` the reasoning, `<|content_text|>` the answer, any other one the part Other. For a turn that stops early, the parser gives the tokens that close it in the template's form.
5. `generate/inkling2_conversation.hpp` keeps the model's state between turns. The first turn reads all of its pieces. A later turn reads only the pieces after the earlier conversation, and the model's own tokens stay as it wrote them. `generate` is a conversation of one turn.
6. `model/inkling2/runner.hpp` gives the GPU runner to the token loop, as the other runners do. It lists what a run still needs before it fails.
7. The CLI finds the family `inkling2_loop` in `config.json`. `generate`, `chat` and `chat-prompt` run Inkling-2-Mini:
   - The default effort is `high`, the template's own default.
   - The expert cache takes 6 GB without `--cache-gb`. ADR-072 replaces this with the automatic cache and the memory watch.
   - `generate` holds 8,192 positions and writes up to 2,048 tokens. `chat` holds 16,384 positions and writes up to 4,096 tokens per turn.
8. Inkling has its own copies of the conversation, the prompt pieces and their encoding. It uses these shared parts as they are: the BPE tokenizer, the stream decoder, the token loop, the sampler, the output callbacks, `python_float_repr` and the input and print helpers of the CLI.

## Alternatives Considered

- Add Inkling to `run_prompt()` and to the `Conversation` of DeepSeek-V4. That changes code that DeepSeek runs, against the owner's rule.
- The effort `none` by default, so that answers come sooner. The model reasons at every effort. On one question with seed 3, it wrote 352 tokens at `none`, 298 at `low` and 397 at `medium`. So the template's default stays.
- The automatic expert cache by default. Without a memory watch, it made macOS swap and slowed decode down to 3.2 tokens/s (ADR-069).
- `serve` in this step. It needs Inkling's tool format, and copies of the runner's state for the prompt reuse between requests. That is a step of its own.

## Consequences

The runs used the M5 Pro on 2026-11-27, with Xcode 27.3 beta 2 and the release build.

- The tokenizer matches Hugging Face on 10,000 strings, with the BPE merges by scan and by heap. The chat format matches `apply_chat_template` on 22 cases, character for character and token for token.
- The end-to-end test answers "Paris" in 52 tokens and then "Rome" in 44 tokens, greedily. The second turn reads fewer than 20 new tokens.
- In a chat with the 6 GB cache, two turns wrote 181 and 200 tokens at 14.3 and 14.8 tokens/s. The second turn read 15 tokens in 1.1 s, and the model knew what the first turn said.
- Most of each answer is reasoning: 180 to 400 tokens before a short answer, so 12 to 27 s at today's speed. Faster decode shortens each answer the most.
- Next: `serve` with Inkling's tool format, two slot sizes in a cache of Inkling's own, prefetch, a memory watch, and prompt passes.
