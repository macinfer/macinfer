"""Writes reference token IDs and chat prompts for the tokenizer tests.

Run it from the repository root, after the gpt-oss-20b metadata files are in models/:

    uvx --from huggingface_hub hf download openai/gpt-oss-20b tokenizer.json chat_template.jinja \
        --local-dir models/gpt-oss-20b
    uv run tools/fixtures/make_tokenizer_fixtures.py

It writes, under tests/data/gpt-oss-20b/ (in git):

  tokenizer_cases.jsonl   10,000 strings with the IDs from the Hugging Face tokenizers library.
                          The design doc's exit test for milestone 2 is a match on all of them.
  chat_cases.jsonl        Conversations rendered by transformers' apply_chat_template with the
                          model's chat_template.jinja, plus the date the template used.
"""

import datetime
import json
import pathlib
import random

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "gpt-oss-20b"
OUT = ROOT / "tests" / "data" / "gpt-oss-20b"

CASE_COUNT = 10_000

WORDS = (
    "the of and to in is was it for on with as by he at from his an were are which this be or "
    "has had one not but its have first new they two after their all who been some time year "
    "inference engine expert cache token Apple Metal tensor kernel GPU decode prefill"
).split()

SPECIAL = ["<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>", "<|call|>",
           "<|endoftext|>", "<|startoftext|>", "<|constrain|>", "<|endofprompt|>"]

# Code point ranges that tokenizers' regex and PCRE2 both know well.
SCRIPT_RANGES = [
    (0x0041, 0x007A),  # Basic Latin letters and the punctuation between them
    (0x00C0, 0x024F),  # Latin-1 Supplement and Latin Extended
    (0x0300, 0x036F),  # combining diacritical marks
    (0x0391, 0x03C9),  # Greek
    (0x0400, 0x04FF),  # Cyrillic
    (0x05D0, 0x05EA),  # Hebrew
    (0x0620, 0x064A),  # Arabic
    (0x0660, 0x0669),  # Arabic-Indic digits
    (0x0900, 0x097F),  # Devanagari, with combining marks
    (0x0E01, 0x0E5B),  # Thai
    (0x3041, 0x30FF),  # Hiragana and Katakana
    (0x4E00, 0x4FFF),  # CJK ideographs
    (0xAC00, 0xAD00),  # Hangul syllables
    (0x1F300, 0x1F64F),  # emoji
    (0xFF10, 0xFF5A),  # full-width digits and letters
]

WHITESPACE = [" ", "  ", "\t", "\n", "\n\n", "\r\n", "   \n", " ", "　", " ",
              "\u0085", " ", " \t ", "\n \n"]

FIXED = [
    "",
    " ",
    "Hello world",
    "Hello, world! How's it going? I'm fine, they're here, we'll see, you'd know, it's OK.",
    "HELLO WORLD'S END. IT'S, THEY'RE, WE'LL",
    "1234567890 12 123 1234 3.14159 1,000,000 2026-11-15",
    "    indented code\n\tdef f(x):\n\t\treturn x ** 2  # square\n",
    "naïve café résumé Zürich Ångström",
    "naïve café",  # combining marks instead of precomposed letters
    "日本語のテキストと漢字",
    "한국어 텍스트",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "Emoji: 😀👍🏽👨‍👩‍👧‍👦🇮🇹",
    "<|start|>user<|message|>Hi<|end|><|start|>assistant",
    "partial <|star and <|end and |> and <| >",
    "a" * 200,
    " " * 50 + "x",
    "\n" * 10,
    "https://example.com/path?q=1&r=two#frag",
    "x^2 + y^2 = z^2; λ → ∞; ∑_{i=0}^{n} i",
    "C++23: std::expected<int, Error> f(); auto [a, b] = g();",
]


def random_word(rng: random.Random) -> str:
    word = rng.choice(WORDS)
    style = rng.random()
    if style < 0.15:
        return word.upper()
    if style < 0.35:
        return word.capitalize()
    return word


def random_script_text(rng: random.Random, length: int) -> str:
    low, high = rng.choice(SCRIPT_RANGES)
    return "".join(chr(rng.randint(low, high)) for _ in range(length))


def random_case(rng: random.Random) -> str:
    parts = []
    for _ in range(rng.randint(1, 12)):
        kind = rng.random()
        if kind < 0.35:
            parts.append(random_word(rng))
        elif kind < 0.45:
            parts.append(str(rng.randint(0, 10 ** rng.randint(1, 12))))
        elif kind < 0.55:
            parts.append(rng.choice(["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'LL"]))
        elif kind < 0.65:
            parts.append("".join(rng.choice("!?.,;:-_()[]{}<>/\\|@#$%^&*+=~`\"'") for _ in
                                 range(rng.randint(1, 4))))
        elif kind < 0.8:
            parts.append(random_script_text(rng, rng.randint(1, 8)))
        elif kind < 0.92:
            parts.append(rng.choice(WHITESPACE))
        else:
            parts.append(rng.choice(SPECIAL))
        if rng.random() < 0.6:
            parts.append(" ")
    return "".join(parts)


def write_tokenizer_cases() -> None:
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    rng = random.Random(1234)
    texts = FIXED + [random_case(rng) for _ in range(CASE_COUNT - len(FIXED))]
    with open(OUT / "tokenizer_cases.jsonl", "w", encoding="utf-8") as out:
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            out.write(json.dumps({"text": text, "ids": ids}, ensure_ascii=False) + "\n")
    print(f"wrote {len(texts)} tokenizer cases")


CONVERSATIONS = [
    {"name": "one user turn",
     "messages": [{"role": "user", "content": "Hello"}],
     "kwargs": {"add_generation_prompt": True}},
    {"name": "system becomes developer instructions",
     "messages": [{"role": "system", "content": "Be brief."},
                  {"role": "user", "content": "What is 2 + 2?"}],
     "kwargs": {"add_generation_prompt": True, "reasoning_effort": "high"}},
    {"name": "developer role first",
     "messages": [{"role": "developer", "content": "Answer in Italian."},
                  {"role": "user", "content": "Ciao"}],
     "kwargs": {"add_generation_prompt": True, "reasoning_effort": "low"}},
    {"name": "multi turn",
     "messages": [{"role": "user", "content": "Name a prime."},
                  {"role": "assistant", "content": "7", "thinking": "Small primes: 2, 3, 5, 7."},
                  {"role": "user", "content": "Another one?"}],
     "kwargs": {"add_generation_prompt": True}},
    {"name": "final assistant turn with thinking",
     "messages": [{"role": "user", "content": "Say hi."},
                  {"role": "assistant", "content": "Hi!", "thinking": "The user wants a greeting."}],
     "kwargs": {"add_generation_prompt": False}},
    {"name": "custom model identity",
     "messages": [{"role": "user", "content": "Who are you?"}],
     "kwargs": {"add_generation_prompt": True, "model_identity": "You are MacInfer's test model."}},
    {"name": "unicode content",
     "messages": [{"role": "user", "content": "Traduci: 日本語 😀 naïve\nsecond line"}],
     "kwargs": {"add_generation_prompt": True}},
]


def write_chat_cases() -> None:
    template = (MODEL / "chat_template.jinja").read_text(encoding="utf-8")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(MODEL / "tokenizer.json"))
    tokenizer.chat_template = template
    with open(OUT / "chat_cases.jsonl", "w", encoding="utf-8") as out:
        for case in CONVERSATIONS:
            # The template writes today's date with strftime_now. Record the date and make
            # sure the render used it, so the C++ test can pass the same date.
            date = datetime.date.today().isoformat()
            text = tokenizer.apply_chat_template(case["messages"], tokenize=False, **case["kwargs"])
            assert f"Current date: {date}" in text, "the date changed during the render, run again"
            ids = tokenizer.encode(text, add_special_tokens=False)
            record = {**case, "date": date, "text": text, "ids": ids}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(CONVERSATIONS)} chat cases")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_tokenizer_cases()
    write_chat_cases()


if __name__ == "__main__":
    main()
