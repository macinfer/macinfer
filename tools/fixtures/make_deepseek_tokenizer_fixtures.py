"""Writes reference token IDs and chat prompts for the DeepSeek-V4 tokenizer tests.

Run it from the repository root. It needs the model's small files in
models/deepseek-v4-flash-0731/: tokenizer.json and the encoding/ folder, which holds
DeepSeek's reference chat encoding, encoding_dsv4.py.

    uv run tools/fixtures/make_deepseek_tokenizer_fixtures.py

It writes, under tests/data/deepseek-v4-flash/ (in git):

  tokenizer_cases.jsonl   10,000 strings with the IDs from the Hugging Face tokenizers library.
  chat_cases.jsonl        Conversations that encode_messages() of encoding_dsv4.py renders, with
                          their IDs, some of them with tools.
  parse_cases.jsonl       Completions with their IDs, and what parse_message_from_completion_text()
                          reads from each: reasoning, answer and tool calls, or its error.

The random strings come from make_tokenizer_fixtures.py, with DeepSeek's added tokens in place
of gpt-oss's special tokens.
"""

import importlib.util
import json
import pathlib
import random

from tokenizers import Tokenizer

import make_tokenizer_fixtures as gpt_oss_fixtures

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "deepseek-v4-flash-0731"
OUT = ROOT / "tests" / "data" / "deepseek-v4-flash"

CASE_COUNT = 10_000

# Added tokens that a chat uses, and two partial forms that must stay ordinary text.
SPECIAL = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>",
           "<think>", "</think>", "｜DSML｜", "<｜latest_reminder｜>", "<dsml:", "</dsml:",
           "<｜User", "<think"]

# DeepSeek's first two pre-split patterns cut numbers of 1 to 3 digits and runs of Chinese
# and Japanese characters, so these strings test where the three patterns meet.
FIXED = [
    "1234567 12 123 1234 3.14159 1,000,000 2026-11-23 ０１２３ ٣٤٥٦",
    "中文English混合123文字",
    "ひらがなカタカナ漢字abc",
    "東京は2026年11月23日です。",
    "The answer is 42.<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜>Be brief.<｜User｜>Hi<｜Assistant｜><think>ok</think>Hello",
    "x1y22z333w4444",
    " 12 345\n6789\t0",
]


def write_tokenizer_cases(tokenizer: Tokenizer) -> None:
    # random_case() picks its special tokens from the module's SPECIAL list.
    gpt_oss_fixtures.SPECIAL = SPECIAL
    rng = random.Random(4321)
    fixed = gpt_oss_fixtures.FIXED + FIXED
    texts = fixed + [gpt_oss_fixtures.random_case(rng) for _ in range(CASE_COUNT - len(fixed))]
    with open(OUT / "tokenizer_cases.jsonl", "w", encoding="utf-8") as out:
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            out.write(json.dumps({"text": text, "ids": ids}, ensure_ascii=False) + "\n")
    print(f"wrote {len(texts)} tokenizer cases")


def load_encoding():
    path = MODEL / "encoding" / "encoding_dsv4.py"
    spec = importlib.util.spec_from_file_location("encoding_dsv4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PRIME = [{"role": "user", "content": "Name a prime."},
         {"role": "assistant", "content": "7", "reasoning_content": "Small primes: 2, 3, 5, 7."},
         {"role": "user", "content": "Another one?"}]

CONVERSATIONS = [
    {"name": "one user turn, chat mode",
     "messages": [{"role": "user", "content": "Hello"}],
     "kwargs": {"thinking_mode": "chat"}},
    {"name": "one user turn, thinking mode",
     "messages": [{"role": "user", "content": "Hello"}],
     "kwargs": {"thinking_mode": "thinking"}},
    {"name": "system prompt, high effort",
     "messages": [{"role": "system", "content": "Be brief."},
                  {"role": "user", "content": "What is 2 + 2?"}],
     "kwargs": {"thinking_mode": "thinking", "reasoning_effort": "high"}},
    {"name": "system prompt, max effort",
     "messages": [{"role": "system", "content": "Be brief."},
                  {"role": "user", "content": "What is 2 + 2?"}],
     "kwargs": {"thinking_mode": "thinking", "reasoning_effort": "max"}},
    {"name": "effort has no effect in chat mode",
     "messages": [{"role": "system", "content": "Be brief."},
                  {"role": "user", "content": "What is 2 + 2?"}],
     "kwargs": {"thinking_mode": "chat", "reasoning_effort": "max"}},
    {"name": "multi turn, thinking, earlier reasoning dropped",
     "messages": PRIME,
     "kwargs": {"thinking_mode": "thinking"}},
    {"name": "multi turn, thinking, earlier reasoning kept",
     "messages": PRIME,
     "kwargs": {"thinking_mode": "thinking", "drop_thinking": False}},
    {"name": "multi turn, chat mode",
     "messages": [{"role": "user", "content": "Name a prime."},
                  {"role": "assistant", "content": "7"},
                  {"role": "user", "content": "Another one?"}],
     "kwargs": {"thinking_mode": "chat"}},
    {"name": "final assistant turn with reasoning",
     "messages": [{"role": "user", "content": "Say hi."},
                  {"role": "assistant", "content": "Hi!",
                   "reasoning_content": "The user wants a greeting."}],
     "kwargs": {"thinking_mode": "thinking"}},
    {"name": "final assistant turn, reasoning kept",
     "messages": PRIME + [{"role": "assistant", "content": "11",
                           "reasoning_content": "The next prime after 7."}],
     "kwargs": {"thinking_mode": "thinking", "drop_thinking": False}},
    {"name": "assistant turn with no reasoning in thinking mode",
     "messages": [{"role": "user", "content": "Say hi."},
                  {"role": "assistant", "content": "Hi!"},
                  {"role": "user", "content": "Again."}],
     "kwargs": {"thinking_mode": "thinking", "drop_thinking": False}},
    {"name": "unicode content",
     "messages": [{"role": "user", "content": "Traduci: 日本語 😀 naïve\nsecond line 12345"}],
     "kwargs": {"thinking_mode": "chat"}},
]


# Tools in OpenAI's form, as encode_messages() takes them on a system message. The key order
# and the unicode text test the JSON that the prompt holds.
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather for a city.",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"},
                                  "days": {"type": "integer", "minimum": 1}},
                   "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search the web. Returns «results» as JSON.",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string"},
                                  "limit": {"type": "number", "default": 2.5},
                                  "filters": {"type": "object"}}}}}


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


# Two calls whose results come back in the other order, and a user message right after the
# results, which merge_tool_messages() joins to the same user turn.
TOOL_ROUND = [
    {"role": "system", "content": "Be brief.", "tools": [WEATHER, SEARCH]},
    {"role": "user", "content": "Weather in Rome, and the news?"},
    {"role": "assistant", "content": "Let me check.",
     "reasoning_content": "Two tools at once.",
     "tool_calls": [call("c1", "get_weather", '{"city": "Rome", "days": 2}'),
                    call("c2", "search",
                         '{"query": "Rome news", "limit": 3, "filters": {"lang": "it"}}')]},
    {"role": "tool", "tool_call_id": "c2", "content": "Rain stops the marathon."},
    {"role": "tool", "tool_call_id": "c1", "content": "{\"sky\": \"sunny\", \"max\": 21}"},
    {"role": "user", "content": "Thanks. And Milan?"},
]

TOOL_CASES = [
    {"name": "tools, chat mode, results out of order",
     "messages": TOOL_ROUND,
     "kwargs": {"thinking_mode": "chat"}},
    {"name": "tools, thinking mode keeps every turn's reasoning",
     "messages": TOOL_ROUND,
     "kwargs": {"thinking_mode": "thinking"}},
    {"name": "tools on an empty system message",
     "messages": [{"role": "system", "content": "", "tools": [WEATHER]},
                  {"role": "user", "content": "Hi"}],
     "kwargs": {"thinking_mode": "chat"}},
    {"name": "arguments of every JSON type",
     "messages": [
         {"role": "system", "content": "", "tools": [SEARCH]},
         {"role": "user", "content": "Go."},
         {"role": "assistant", "content": "",
          "tool_calls": [
              call("a", "search",
                   '{"s": "a \\"quoted\\"\\nline", "n": 3, "f": 0.5, "big": 1e16, '
                   '"small": 1e-05, "b": true, "z": null, '
                   '"list": [1, "two", {"x": []}], "obj": {"k": "日本", "e": {}}}'),
              call("b", "search", "{}"),
              call("c", "search", "not json")]},
         {"role": "tool", "tool_call_id": "a", "content": "one"},
         {"role": "tool", "tool_call_id": "b", "content": [
             {"type": "text", "text": "part one"}, {"type": "image_url"}]},
         {"role": "tool", "tool_call_id": "c", "content": "three"}],
     "kwargs": {"thinking_mode": "chat"}},
]


def write_chat_cases(tokenizer: Tokenizer) -> None:
    encoding = load_encoding()
    cases = list(CONVERSATIONS)
    # DeepSeek's own test of a multi-turn conversation in thinking mode, without tools.
    own = json.loads((MODEL / "encoding" / "tests" / "test_input_2.json").read_text("utf-8"))
    cases.append({"name": "DeepSeek's test case 2", "messages": own,
                  "kwargs": {"thinking_mode": "thinking"}})
    # DeepSeek's own test of a tool call in thinking mode. Its test puts the tools on the
    # system message, and so does this case.
    own = json.loads((MODEL / "encoding" / "tests" / "test_input_1.json").read_text("utf-8"))
    own["messages"][0]["tools"] = own["tools"]
    cases.append({"name": "DeepSeek's test case 1", "messages": own["messages"],
                  "kwargs": {"thinking_mode": "thinking"}})
    cases += TOOL_CASES
    with open(OUT / "chat_cases.jsonl", "w", encoding="utf-8") as out:
        for case in cases:
            text = encoding.encode_messages(case["messages"], **case["kwargs"])
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            record = {**case, "text": text, "ids": ids}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} chat cases")


EOS = "<｜end▁of▁sentence｜>"
DSML = "｜DSML｜"


def completions(prompt: str, marker: str) -> list:
    """The assistant turns of a prompt: the text after each marker, up to the next user."""
    out, start = [], 0
    while (found := prompt.find(marker, start)) >= 0:
        start = found + len(marker)
        end = prompt.find("<｜User｜>", start)
        text = prompt[start:] if end < 0 else prompt[start:end]
        if text:  # the prompt's own end: the turn that the model would write
            out.append(text)
    return out


def block(calls: str) -> str:
    return f"\n\n<{DSML}tool_calls>\n{calls}\n</{DSML}tool_calls>"


def invoke(name: str, parameters: str) -> str:
    return f"<{DSML}invoke name=\"{name}\">\n{parameters}\n</{DSML}invoke>"


def param(name: str, string: str, value: str) -> str:
    return f"<{DSML}parameter name=\"{name}\" string=\"{string}\">{value}</{DSML}parameter>"


def parse_cases(encoding) -> list:
    """Completions for the output parser: the assistant turns that the chat cases render,
    hand-written answers, and blocks that break the rules of parse_tool_calls()."""
    cases = []
    own = json.loads((MODEL / "encoding" / "tests" / "test_input_1.json").read_text("utf-8"))
    own["messages"][0]["tools"] = own["tools"]
    prompt = encoding.encode_messages(own["messages"], thinking_mode="thinking")
    for i, text in enumerate(completions(prompt, "<｜Assistant｜><think>")):
        cases.append((f"DeepSeek's test case 1, turn {i + 1}", "thinking", text))
    for mode, marker in [("chat", "<｜Assistant｜></think>"), ("thinking", "<｜Assistant｜><think>")]:
        prompt = encoding.encode_messages(TOOL_ROUND, thinking_mode=mode)
        for text in completions(prompt, marker):
            cases.append((f"two calls, {mode} mode", mode, text))
    prompt = encoding.encode_messages(TOOL_CASES[3]["messages"], thinking_mode="chat")
    for text in completions(prompt, "<｜Assistant｜></think>"):
        cases.append(("arguments of every JSON type", "chat", text))
    good = invoke("get_weather", param("city", "true", "Rome"))
    cases += [
        ("plain answer", "chat", "Hello there." + EOS),
        ("reasoning and answer", "thinking", "Think first.</think>Answer." + EOS),
        ("an answer with a blank line and a tag", "chat", "a\n\n<b>bold</b>\n\n<" + EOS),
        ("a call with no arguments", "chat", block(invoke("now", "")) + EOS),
        ("text before a call", "chat", "Checking.\n\n" + block(good)[2:] + EOS),
        ("the marker inside the answer", "chat", f"x {DSML} y" + EOS),
        ("a flag that is not true or false", "chat",
         block(invoke("f", param("a", "maybe", "1"))) + EOS),
        ("text after the block", "chat", block(good) + "more" + EOS),
        ("a parameter twice", "chat",
         block(invoke("f", param("a", "true", "1") + "\n" + param("a", "true", "2"))) + EOS),
        ("a block that does not end", "chat", block(good)[:40]),
    ]
    return cases


def write_parse_cases(tokenizer: Tokenizer) -> None:
    encoding = load_encoding()
    cases = parse_cases(encoding)
    with open(OUT / "parse_cases.jsonl", "w", encoding="utf-8") as out:
        for name, mode, text in cases:
            record = {"name": name, "thinking_mode": mode, "text": text,
                      "ids": tokenizer.encode(text, add_special_tokens=False).ids}
            try:
                parsed = encoding.parse_message_from_completion_text(text, thinking_mode=mode)
                record["expected"] = {
                    "reasoning": parsed["reasoning_content"],
                    "answer": parsed["content"],
                    "tool_calls": [{"name": c["function"]["name"],
                                    "arguments": c["function"]["arguments"]}
                                   for c in parsed["tool_calls"]]}
            except (AssertionError, ValueError) as error:
                record["error"] = str(error)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} parse cases")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    write_tokenizer_cases(tokenizer)
    write_chat_cases(tokenizer)
    write_parse_cases(tokenizer)


if __name__ == "__main__":
    main()
