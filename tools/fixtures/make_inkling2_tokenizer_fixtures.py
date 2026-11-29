"""Writes reference token IDs and chat prompts for the Inkling-2-Mini tokenizer tests.

Run it from the repository root. It needs the model's small files in models/inkling-2-mini/:
tokenizer.json, tokenizer_config.json and chat_template.jinja.

    uv run --group fixtures tools/fixtures/make_inkling2_tokenizer_fixtures.py

It writes, under tests/data/inkling-2-mini/ (in git):

  tokenizer_cases.jsonl   10,000 strings with the IDs from the Hugging Face tokenizers library.
  chat_cases.jsonl        Conversations that transformers' apply_chat_template renders with the
                          model's chat_template.jinja, with their IDs. Some have tools, tool
                          calls and tool results, for `macinfer serve`.

The random strings come from make_tokenizer_fixtures.py, with Inkling's added tokens in place
of gpt-oss's special tokens.
"""

import json
import pathlib
import random

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

import make_tokenizer_fixtures as gpt_oss_fixtures

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "inkling-2-mini"
OUT = ROOT / "tests" / "data" / "inkling-2-mini"

CASE_COUNT = 10_000

# Added tokens that a chat uses, and two partial forms that must stay ordinary text.
SPECIAL = ["<|message_user|>", "<|message_model|>", "<|message_system|>", "<|content_text|>",
           "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>",
           "<|endoftext|>", "<|begin_of_text|>", "<|message_user", "<|content"]

FIXED = [
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
    "<|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_thinking|>ok"
    "<|end_message|><|message_model|><|content_text|>Hello<|end_message|>"
    "<|content_model_end_sampling|>",
    "1234567 12 123 1234 3.14159 1,000,000 2026-11-27",
    "Thinking effort level: 0.99",
]


def write_tokenizer_cases(tokenizer: Tokenizer) -> None:
    # random_case() picks its special tokens from the module's SPECIAL list.
    gpt_oss_fixtures.SPECIAL = SPECIAL
    rng = random.Random(2027)
    fixed = gpt_oss_fixtures.FIXED + FIXED
    texts = fixed + [gpt_oss_fixtures.random_case(rng) for _ in range(CASE_COUNT - len(fixed))]
    with open(OUT / "tokenizer_cases.jsonl", "w", encoding="utf-8") as out:
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            out.write(json.dumps({"text": text, "ids": ids}, ensure_ascii=False) + "\n")
    print(f"wrote {len(texts)} tokenizer cases")


PRIME = [{"role": "user", "content": "Name a prime."},
         {"role": "assistant", "content": "7", "reasoning_content": "Small primes: 2, 3, 5, 7."},
         {"role": "user", "content": "Another one?"}]

CONVERSATIONS = [
    {"name": "one user turn, the template's default effort",
     "messages": [{"role": "user", "content": "Hello"}], "kwargs": {}},
    {"name": "system prompt",
     "messages": [{"role": "system", "content": "Be brief."},
                  {"role": "user", "content": "What is 2 + 2?"}],
     "kwargs": {"reasoning_effort": "low"}},
    {"name": "two system messages before the user",
     "messages": [{"role": "system", "content": "Be brief."},
                  {"role": "system", "content": "Answer in Italian."},
                  {"role": "user", "content": "Hi"}],
     "kwargs": {"reasoning_effort": "none"}},
    {"name": "only a system message: the effort comes last",
     "messages": [{"role": "system", "content": "Be brief."}], "kwargs": {"reasoning_effort": "high"}},
    {"name": "multi turn with reasoning",
     "messages": PRIME, "kwargs": {"reasoning_effort": "medium"}},
    {"name": "final assistant turn",
     "messages": PRIME + [{"role": "assistant", "content": "11",
                           "reasoning_content": "The next prime after 7."}],
     "kwargs": {"reasoning_effort": "medium"}},
    {"name": "assistant turn with reasoning and no text",
     "messages": [{"role": "user", "content": "Think only."},
                  {"role": "assistant", "content": "", "reasoning_content": "Hmm."},
                  {"role": "user", "content": "Now answer."}],
     "kwargs": {"reasoning_effort": "low"}},
    {"name": "assistant turn with no reasoning and no text",
     "messages": [{"role": "user", "content": "Say nothing."},
                  {"role": "assistant", "content": ""},
                  {"role": "user", "content": "Thanks."}],
     "kwargs": {"reasoning_effort": "none"}},
    {"name": "empty user text",
     "messages": [{"role": "user", "content": ""}], "kwargs": {"reasoning_effort": "none"}},
    {"name": "system message after the first user turn",
     "messages": [{"role": "user", "content": "Hi"},
                  {"role": "system", "content": "From now on, be formal."},
                  {"role": "user", "content": "Hello again"}],
     "kwargs": {"reasoning_effort": "xhigh"}},
    {"name": "unicode content",
     "messages": [{"role": "user", "content": "Traduci: 日本語 😀 naïve\nsecond line 12345"}],
     "kwargs": {"reasoning_effort": "max"}},
]

# Tools as OpenAI sends them, and one bare function with no description and no parameters. The
# template sorts every key of a spec, so the keys here are out of order on purpose.
WEATHER = {"type": "function",
           "function": {"name": "get_weather",
                        "description": "Il meteo di una città, in °C.",
                        "parameters": {"type": "object",
                                       "required": ["city"],
                                       "properties": {"unit": {"type": "string",
                                                               "enum": ["c", "f"]},
                                                      "city": {"type": "string"}}}}}
BASH = {"type": "function",
        "function": {"name": "bash", "description": "Run a shell command.",
                     "parameters": {"type": "object",
                                    "properties": {"command": {"type": "string"},
                                                   "timeout": {"type": "number"}}}}}
NOW = {"name": "now"}


def call(id_: str, name: str, args: dict) -> dict:
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


TOOL_CONVERSATIONS = [
    {"name": "tools and one user turn",
     "messages": [{"role": "user", "content": "Che tempo fa a Torino?"}],
     "kwargs": {"tools": [WEATHER, BASH], "reasoning_effort": "high"}},
    {"name": "tools after a system prompt",
     "messages": [{"role": "system", "content": "You are an agent."},
                  {"role": "user", "content": "What time is it?"}],
     "kwargs": {"tools": [NOW], "reasoning_effort": "low"}},
    {"name": "a tool round with reasoning",
     "messages": [{"role": "user", "content": "Che tempo fa a Torino?"},
                  {"role": "assistant", "content": "",
                   "reasoning_content": "I need the weather tool.",
                   "tool_calls": [call("call_1", "get_weather", {"unit": "c", "city": "Torino"})]},
                  {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 7.5}"},
                  {"role": "assistant", "content": "A Torino ci sono 7,5 °C.",
                   "reasoning_content": "The tool says 7.5."},
                  {"role": "user", "content": "Grazie!"}],
     "kwargs": {"tools": [WEATHER], "reasoning_effort": "medium"}},
    {"name": "two calls with nested arguments and two results",
     "messages": [{"role": "user", "content": "Count the files, then wait."},
                  {"role": "assistant", "content": "Running both.",
                   "tool_calls": [
                       call("toolu_a", "bash", {"timeout": 30, "command": "ls -1 | wc -l\necho \"done\""}),
                       call("toolu_b", "bash", {"command": "sleep 1",
                                                "options": {"z": [1, 2.5, None, True], "a": "ü"},
                                                "big": 1e20, "small": 1e-05})]},
                  {"role": "tool", "tool_call_id": "toolu_a", "content": "42\ndone"},
                  {"role": "tool", "tool_call_id": "toolu_b", "content": ""},
                  {"role": "user", "content": "And now?"}],
     "kwargs": {"tools": [BASH], "reasoning_effort": "none"}},
    {"name": "a call with no arguments and a result with no matching call",
     "messages": [{"role": "user", "content": "Time?"},
                  {"role": "assistant", "content": "",
                   "tool_calls": [call("c1", "now", {})]},
                  {"role": "tool", "tool_call_id": "c1", "content": "12:00"},
                  {"role": "tool", "tool_call_id": "unknown", "content": "stray"}],
     "kwargs": {"tools": [NOW], "reasoning_effort": "high"}},
    {"name": "a user turn of two text parts",
     "messages": [{"role": "user", "content": [{"type": "text", "text": "Part one."},
                                               {"type": "text", "text": "Part two."}]}],
     "kwargs": {"reasoning_effort": "high"}},
]

# Every named effort and a few numbers: the prompt writes the number, and 0 as "0".
EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max", 0.0, 0.5, 0.25, 0.95]


def write_chat_cases(tokenizer: Tokenizer) -> None:
    template_tokenizer = PreTrainedTokenizerFast.from_pretrained(MODEL)
    cases = list(CONVERSATIONS) + TOOL_CONVERSATIONS
    for effort in EFFORTS:
        cases.append({"name": f"effort {effort!r}",
                      "messages": [{"role": "user", "content": "Hello"}],
                      "kwargs": {"reasoning_effort": effort}})
    with open(OUT / "chat_cases.jsonl", "w", encoding="utf-8") as out:
        for case in cases:
            text = template_tokenizer.apply_chat_template(case["messages"], tokenize=False,
                                                          **case["kwargs"])
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            row = dict(case, text=text, ids=ids)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} chat cases")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    write_tokenizer_cases(tokenizer)
    write_chat_cases(tokenizer)


if __name__ == "__main__":
    main()
