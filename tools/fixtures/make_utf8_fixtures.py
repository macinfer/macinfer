"""Writes the UTF-8 reference cases for tests/tokenizer/stream_decoder_test.cpp.

Run it from the repository root:

    uv run tools/fixtures/make_utf8_fixtures.py

Each line of tests/fixtures/utf8/replace_cases.jsonl holds random bytes and the text that
Python's bytes.decode("utf-8", errors="replace") makes of them, both in hex. Python puts one
U+FFFD for each maximal subpart, as the Unicode Standard recommends, so the C++ decoder is
checked against an independent implementation. Most bytes come from the ranges where the
rules have edge cases: continuation bytes, C0 to C2, E0, ED, F0, F4 and F5 to FF.

The output file is small, and the repository keeps it.
"""

import json
import pathlib
import random

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "utf8"

INTERESTING = (
    list(range(0x80, 0xC3))  # continuation bytes, then C0 and C1 (never valid), then C2
    + [
        0xDF,
        0xE0,
        0xE1,
        0xEC,
        0xED,
        0xEE,
        0xEF,
        0xF0,
        0xF1,
        0xF3,
        0xF4,
        0xF5,
        0xF8,
        0xFF,
    ]
    + [0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF] * 4  # the edges of the second-byte ranges
)


def random_case(rng: random.Random) -> bytes:
    out = bytearray()
    for _ in range(rng.randint(0, 12)):
        choice = rng.random()
        if choice < 0.25:
            out.append(rng.randint(0x20, 0x7E))
        elif choice < 0.45:
            # A whole valid character, sometimes cut short below.
            code_point = rng.choice(
                [
                    rng.randint(0x80, 0x7FF),
                    rng.randint(0x800, 0xFFFF),
                    rng.randint(0x10000, 0x10FFFF),
                ]
            )
            if 0xD800 <= code_point <= 0xDFFF:
                code_point = 0xFFFD
            encoded = chr(code_point).encode("utf-8")
            out += encoded[: rng.randint(1, len(encoded))]
        else:
            out.append(rng.choice(INTERESTING))
    return bytes(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    # The example in the Unicode Standard, section 3.9.
    cases = [bytes.fromhex("61F18080E180C262806380BF64")]
    cases += [random_case(rng) for _ in range(1500)]
    with open(OUT / "replace_cases.jsonl", "w", encoding="utf-8") as f:
        for raw in cases:
            text = raw.decode("utf-8", errors="replace").encode("utf-8")
            f.write(json.dumps({"bytes": raw.hex(), "text": text.hex()}) + "\n")
    print(f"wrote {len(cases)} cases to {OUT / 'replace_cases.jsonl'}")


if __name__ == "__main__":
    main()
