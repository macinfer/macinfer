"""Encode speed of Hugging Face tokenizers and tiktoken, on the same text sets as bench_tokenizer.

    uv run --with tiktoken bench/competitors/tokenizer_speed.py <tokenizer.json> \
        [--runs N] --set NAME FILE... [--set NAME FILE...]

The arguments, the .jsonl rule and the checksum are the same as in bench/tokenizer.cpp, so
equal checksums mean equal token IDs. Both libraries run on one thread. Special-token text is
encoded as ordinary text, as bench_tokenizer does.

tiktoken has no file for the gpt-oss vocabulary on disk, so this script builds one from
tokenizer.json: it undoes the GPT-2 byte-to-unicode mapping of each vocabulary entry. In this
vocabulary the token ID of a normal entry is also its merge rank.

The time includes the Python call and the conversion of the IDs to a Python list. With
documents of 64 KiB and more, that cost is small but not zero.
"""

import json
import os
import sys
import time

# Set before the import, so that Hugging Face starts no thread pool.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import tiktoken
import tokenizers

DOCUMENT_BYTES = 64 * 1024


def read_jsonl(path):
    documents, current, size = [], None, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            if current is None:
                current, size = text, len(text.encode())
            else:
                current, size = current + "\n" + text, size + 1 + len(text.encode())
            if size > DOCUMENT_BYTES:
                documents.append(current)
                current = None
    if current is not None:
        documents.append(current)
    return documents


def parse_args(argv):
    runs, sets = 10, []
    i = 0
    while i < len(argv):
        if argv[i] == "--runs":
            runs = int(argv[i + 1])
            i += 2
        elif argv[i] == "--set":
            sets.append((argv[i + 1], []))
            i += 2
        elif sets:
            sets[-1][1].append(argv[i])
            i += 1
        else:
            sys.exit(f"error: {argv[i]} comes before the first --set")
    return runs, sets


def load_documents(files):
    documents = []
    for path in files:
        if path.endswith(".jsonl"):
            documents += read_jsonl(path)
        else:
            with open(path, encoding="utf-8") as f:
                documents.append(f.read())
    return documents


def tiktoken_from_tokenizer_json(spec):
    # GPT-2 bytes_to_unicode, reversed: one character back to one byte.
    printable = (
        list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    )
    to_byte = {chr(b): b for b in printable}
    extra = 0
    for b in range(256):
        if b not in printable:
            to_byte[chr(256 + extra)] = b
            extra += 1
    ranks = {
        bytes(to_byte[c] for c in token): i
        for token, i in spec["model"]["vocab"].items()
    }
    split = next(
        s for s in spec["pre_tokenizer"]["pretokenizers"] if s["type"] == "Split"
    )
    specials = {t["content"]: t["id"] for t in spec["added_tokens"]}
    return tiktoken.Encoding(
        "gpt-oss-local",
        pat_str=split["pattern"]["Regex"],
        mergeable_ranks=ranks,
        special_tokens=specials,
    )


def checksum(all_ids):
    s = 0
    for ids in all_ids:
        for i in ids:
            s = (s * 1000003 + i) & 0xFFFFFFFFFFFFFFFF
    return s


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    path = sys.argv[1]
    runs, sets = parse_args(sys.argv[2:])
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    hf = tokenizers.Tokenizer.from_file(path)
    hf.encode_special_tokens = True  # "<|start|>" as ordinary text
    tk = tiktoken_from_tokenizer_json(spec)
    libraries = [
        (
            f"tokenizers {tokenizers.__version__}",
            lambda d: hf.encode(d, add_special_tokens=False).ids,
        ),
        (f"tiktoken {tiktoken.__version__}", tk.encode_ordinary),
    ]
    print(f"best of {runs} runs, one thread")
    for name, files in sets:
        documents = load_documents(files)
        size = sum(len(d.encode()) for d in documents)
        for library, encode in libraries:
            best = float("inf")
            for _ in range(runs):
                start = time.perf_counter()
                out = [encode(d) for d in documents]
                best = min(best, time.perf_counter() - start)
            tokens = sum(len(ids) for ids in out)
            print(
                f"{name:<8} {library:<18} {tokens:8} tokens  encode {size / best / 1e6:5.1f} MB/s"
                f"  {tokens / best / 1e6:5.2f} Mtok/s  checksum {checksum(out):016x}"
            )


if __name__ == "__main__":
    main()
