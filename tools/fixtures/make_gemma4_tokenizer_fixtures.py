"""Writes 10,000 reference token ID cases for the real Gemma 4 tokenizer test.

Run from the repository root with models/gemma-4-26b-a4b-it/tokenizer.json on disk:

    uv run tools/fixtures/make_gemma4_tokenizer_fixtures.py

Writes tests/data/gemma4/tokenizer_cases.jsonl (10,000 strings with their IDs from the
Hugging Face tokenizers library).
"""

import json
import pathlib
import random

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

import make_tokenizer_fixtures as gpt_oss_fixtures

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "gemma-4-26b-a4b-it"
OUT = ROOT / "tests" / "data" / "gemma4"

CASE_COUNT = 10_000

# Gemma 4 special tokens plus two partial forms that must stay ordinary text.
SPECIAL = [
    "<bos>",
    "<eos>",
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
    "<|think|>",
    "<|tool>",
    "<tool|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    '<|"|>',
    "<|turn",
    "<|channel",
]

FIXED = [
    "<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHello!<turn|>\n<|turn>model\n",
    "<|channel>thought\nLet me check.<channel|>The answer is 42.<turn|>",
    '<|tool_call>call:get_weather{city:<|"|>Turin<|"|>}<tool_call|>',
    "  leading spaces and   multiple   spaces  ",
    "1234567 12 123 1234 3.14159 1,000,000 2026-12-13",
    "Traduci: 日本語 😀 naïve\nsecond line\r\nthird\tline",
]


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city.",
        "parameters": {
            "type": "object",
            "required": ["city"],
            "properties": {
                "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit."},
                "city": {"type": "string", "description": "City name."},
            },
        },
    },
}

CHAT_CASES = [
    {
        "name": "simple user no thinking",
        "messages": [{"role": "user", "content": "Hello"}],
        "kwargs": {"enable_thinking": False},
    },
    {
        "name": "simple user with thinking",
        "messages": [{"role": "user", "content": "Hello"}],
        "kwargs": {"enable_thinking": True},
    },
    {
        "name": "system and user no thinking",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2 + 2?"},
        ],
        "kwargs": {"enable_thinking": False},
    },
    {
        "name": "system and user with thinking",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2 + 2?"},
        ],
        "kwargs": {"enable_thinking": True},
    },
    {
        "name": "multi turn strips old thinking",
        "messages": [
            {"role": "user", "content": "Name a prime."},
            {"role": "assistant", "content": "7", "reasoning_content": "2, 3, 5, 7."},
            {"role": "user", "content": "Another one?"},
        ],
        "kwargs": {"enable_thinking": True},
    },
    {
        "name": "tools declaration",
        "messages": [
            {"role": "system", "content": "Use tools when needed."},
            {"role": "user", "content": "Weather in Turin?"},
        ],
        "kwargs": {"enable_thinking": True, "tools": [WEATHER]},
    },
    {
        "name": "tool call and response",
        "messages": [
            {"role": "user", "content": "Weather in Turin?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Need weather tool.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Turin", "unit": "c"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": '{"temp": 18}'},
        ],
        "kwargs": {"enable_thinking": True, "tools": [WEATHER]},
    },
]


def write_chat_cases(raw_tok: Tokenizer) -> None:
    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(MODEL / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.chat_template = (MODEL / "chat_template.jinja").read_text(encoding="utf-8")
    with open(OUT / "chat_cases.jsonl", "w", encoding="utf-8") as out:
        for case in CHAT_CASES:
            kwargs = dict(case["kwargs"])
            kwargs.setdefault("add_generation_prompt", True)
            rendered = fast.apply_chat_template(case["messages"], tokenize=False, **kwargs)
            ids = raw_tok.encode(rendered, add_special_tokens=False).ids
            row = {
                "name": case["name"],
                "messages": case["messages"],
                "kwargs": case["kwargs"],
                "rendered": rendered,
                "ids": ids,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(CHAT_CASES)} chat cases to {OUT / 'chat_cases.jsonl'}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    gpt_oss_fixtures.SPECIAL = SPECIAL
    rng = random.Random(2028)
    fixed = gpt_oss_fixtures.FIXED + FIXED
    texts = fixed + [gpt_oss_fixtures.random_case(rng) for _ in range(CASE_COUNT - len(fixed))]
    with open(OUT / "tokenizer_cases.jsonl", "w", encoding="utf-8") as out:
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            out.write(json.dumps({"text": text, "ids": ids}, ensure_ascii=False) + "\n")
    print(f"wrote {len(texts)} tokenizer cases to {OUT / 'tokenizer_cases.jsonl'}")
    write_chat_cases(tokenizer)


if __name__ == "__main__":
    main()
