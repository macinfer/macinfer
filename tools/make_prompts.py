"""Writes the fixed benchmark prompts in bench/prompts/.

Run it from the repository root:

    uv run tools/make_prompts.py

The design doc's metrics need three prompts (Benchmark against other engines, "Metrics"):

    p32.txt     32 tokens: a short question, for decode speed (256 new tokens after it)
    p1024.txt   1,024 tokens: project notes to summarize, for prefill speed
    p8192.txt   8,192 tokens: C++ code to review, for prefill speed

The counts are gpt-oss-20b tokens of the file text alone, with no special tokens. An engine
that wraps the text in its chat format adds the template's tokens.

The text comes from this repository, so the prompts have no license questions. Each prompt
is an instruction followed by files, cut at the exact token count: first at a line end, then
word by word, then character by character.

The prompts must stay the same, or results stop being comparable. So the script does not
overwrite a prompt file that exists. Pass --force to write them again.
"""

import argparse
import pathlib
import sys

import tokenizers

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "prompts"

PROMPTS = {
    "p32.txt": (
        32,
        (
            "Explain how a hash table with linear probing finds a key. Give a short C++ "
            "example with three keys, and say what happens when the table is full."
        ),
        [],
    ),
    "p1024.txt": (
        1024,
        (
            "Summarize the following project notes in five short points. Then list the two "
            "biggest risks for the project.\n\n"
        ),
        [
            "README.md",
            "bench/README.md",
            "docs/adr/ADR-002-pcre2-jit.md",
            "docs/adr/ADR-003-bpe-speed.md",
        ],
    ),
    "p8192.txt": (
        8192,
        (
            "Review the following C++ code from an inference engine. List the three most "
            "likely bugs, each with its file, its line and a fix.\n\n"
        ),
        [
            "src/experts/cache_policy.cpp",
            "src/experts/expert_store.cpp",
            "src/experts/reader.cpp",
            "src/experts/slot_pool.cpp",
            "src/tokenizer/bpe.cpp",
            "src/tokenizer/hash_tables.cpp",
            "src/core/safetensors.cpp",
            "src/metal/command_queue.cpp",
        ],
    ),
}


def count(tokenizer: tokenizers.Tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def longest_prefix(tokenizer, text: str, tokens: int, cuts: list[int]) -> int:
    """The largest cut position whose prefix has at most `tokens` tokens."""
    low, high = 0, len(cuts) - 1
    best = 0
    while low <= high:
        middle = (low + high) // 2
        if count(tokenizer, text[: cuts[middle]]) <= tokens:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return cuts[best]


def cut_to(tokenizer, text: str, tokens: int) -> str:
    if count(tokenizer, text) < tokens:
        sys.exit(f"error: the text has fewer than {tokens} tokens")
    # A prefix at a line end, then at a word end, then at any character. Token counts of
    # prefixes rise almost always by one, so the last step nearly always lands exactly.
    lines = [i + 1 for i, c in enumerate(text) if c == "\n"]
    end = longest_prefix(tokenizer, text, tokens, [0, *lines])
    words = [i for i in range(end, len(text)) if text[i] == " "]
    end = longest_prefix(tokenizer, text, tokens, [end, *words])
    for i in range(end, len(text) + 1):
        if count(tokenizer, text[:i]) == tokens:
            return text[:i]
        if count(tokenizer, text[:i]) > tokens:
            break
    sys.exit(f"error: no prefix has exactly {tokens} tokens")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing prompts"
    )
    parser.add_argument(
        "--tokenizer", default=str(ROOT / "models/gpt-oss-20b/tokenizer.json")
    )
    args = parser.parse_args()
    tokenizer = tokenizers.Tokenizer.from_file(args.tokenizer)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (tokens, instruction, files) in PROMPTS.items():
        path = OUT / name
        if path.exists() and not args.force:
            print(
                f"keep {path.relative_to(ROOT)}: it exists (use --force to replace it)"
            )
            continue
        text = instruction
        for file in files:
            text += (
                f"=== {file} ===\n" + (ROOT / file).read_text(encoding="utf-8") + "\n"
            )
        if files:
            text = cut_to(tokenizer, text, tokens)
        elif count(tokenizer, text) != tokens:
            sys.exit(f"error: {name} has {count(tokenizer, text)} tokens, not {tokens}")
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}: {count(tokenizer, text)} tokens")


if __name__ == "__main__":
    main()
