"""How often the DSpark drafter of DeepSeek-V4-Flash guesses the main model's tokens (ADR-063).

Run it from the repository root, after the two steps of bench_v4_dspark:

    uv run tools/dspark.py DRAFTS.jsonl RECORD_DIR

DRAFTS.jsonl is the output of `bench_v4_dspark draft`: one line per block, with the 5 drafts
of the block, the main model's greedy tokens at their positions, and the confidence head's
value per draft. RECORD_DIR is the output of `bench_v4_dspark record`, with the 16 most
likely tokens and their probabilities at each position.

The script prints:

    acceptance     per draft position: how often the draft is right when every draft
                   before it is right. Greedy speculative decoding keeps the drafts up to
                   the first wrong one, so a block of d drafts gives 1 + min(a, d) tokens
                   per verify pass, with a the right drafts before the first wrong one.
    by kind        the same for each kind of prompt (code, prose, structured, reasoning)
    confidence     the drafter's own guess of its right drafts: verify a draft only while
                   its confidence passes a limit. Fewer drafts per pass waste less work.
    temperature 1  the acceptance of speculative sampling at temperature 1, from the main
                   model's probabilities on the greedy text. A draft d is accepted with the
                   main model's probability of d. Past the first draft that differs from the
                   greedy token, the text is not known, so that part counts as rejected: the
                   result is a lower bound.
"""

import argparse
import collections
import json
import math
import pathlib

from safetensors.numpy import load_file

BLOCK = 5


def load_blocks(path: pathlib.Path) -> list[dict]:
    """The blocks with all BLOCK answers known: the ones near the end of a reply have fewer."""
    blocks = [json.loads(line) for line in path.read_text().splitlines() if line]
    return [b for b in blocks if len(b["truth"]) == BLOCK]


def per_pass(blocks: list[dict], drafts: int) -> float:
    """Tokens per verify pass with `drafts` drafts per block."""
    return 1 + sum(min(b["accepted"], drafts) for b in blocks) / len(blocks)


def acceptance_line(blocks: list[dict]) -> str:
    """The share of right drafts at each position, given that every draft before it was right."""
    parts = []
    for j in range(BLOCK):
        reached = [b for b in blocks if b["accepted"] >= j]
        right = sum(1 for b in reached if b["accepted"] > j)
        parts.append(f"{100 * right / len(reached):5.1f}%" if reached else "   - ")
    return " ".join(parts)


def report_acceptance(blocks: list[dict]) -> None:
    print(f"{len(blocks)} blocks with {BLOCK} known answers")
    counts = collections.Counter(b["accepted"] for b in blocks)
    shares = " ".join(f"{a}: {100 * counts[a] / len(blocks):4.1f}%" for a in range(BLOCK + 1))
    print(f"right drafts before the first wrong one: {shares}")
    print(f"draft 1 to {BLOCK} right, given the drafts before were right: {acceptance_line(blocks)}")
    for d in range(1, BLOCK + 1):
        print(f"  {d} drafts per pass: {per_pass(blocks, d):.2f} tokens per verify pass")

    print("\nby kind:              drafts 1 to 5 right            tokens per pass with 1..5 drafts")
    by_kind = collections.defaultdict(list)
    for b in blocks:
        by_kind[b["kind"]].append(b)
    for kind, group in sorted(by_kind.items()):
        passes = " ".join(f"{per_pass(group, d):.2f}" for d in range(1, BLOCK + 1))
        print(f"  {kind:<11} {len(group):5} {acceptance_line(group)}   {passes}")

    print("\nby prompt: tokens per verify pass with 3 drafts")
    by_id = collections.defaultdict(list)
    for b in blocks:
        by_id[b["id"]].append(b)
    for prompt, group in by_id.items():
        print(f"  {prompt:<22} {len(group):4} blocks {per_pass(group, 3):.2f}")


def report_confidence(blocks: list[dict]) -> None:
    """Verify the leading drafts whose confidence passes a limit, at most BLOCK of them."""
    print("\nconfidence: verify the drafts up to the first one under the limit")
    values = sorted(c for b in blocks for c in b["confidence"])
    print("  limit     drafts per pass  tokens per pass  right share of verified drafts")
    for q in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9):
        limit = values[min(len(values) - 1, int(q * len(values)))] if q > 0 else -math.inf
        verified = tokens = right = 0
        for b in blocks:
            d = 0
            while d < BLOCK and b["confidence"][d] >= limit:
                d += 1
            verified += d
            got = min(b["accepted"], d)
            tokens += 1 + got
            right += got
        name = "none" if q == 0 else f"q{int(100 * q):02d} {limit:7.2f}"
        share = f"{100 * right / verified:5.1f}%" if verified else "  -  "
        print(f"  {name:<14} {verified / len(blocks):5.2f}            "
              f"{tokens / len(blocks):5.2f}            {share}")


def report_sampling(blocks: list[dict], record_dir: pathlib.Path) -> None:
    """Speculative sampling at temperature 1 on the greedy text, as a lower bound."""
    records = {}
    for b in blocks:
        if b["id"] not in records:
            records[b["id"]] = load_file(record_dir / f"{b['id']}.safetensors")
    totals = collections.defaultdict(float)
    for b in blocks:
        record = records[b["id"]]
        top_ids, top_probs = record["top_ids"], record["top_probs"]
        alive = 1.0
        for i, draft in enumerate(b["drafts"]):
            # Row p + 1 + i of the record holds the distribution of the token at p + 2 + i,
            # after the greedy tokens up to p + 1 + i.
            row = b["position"] + 1 + i
            hits = top_probs[row][top_ids[row] == draft]
            alive *= float(hits[0]) if len(hits) else 0.0
            totals[i + 1] += alive
            if draft != b["truth"][i]:
                break
    print("\ntemperature 1 (lower bound): tokens per verify pass with 1..5 drafts")
    expected = 1.0
    parts = []
    for d in range(1, BLOCK + 1):
        expected += totals[d] / len(blocks)
        parts.append(f"{expected:.2f}")
    print("  " + " ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("drafts", type=pathlib.Path, help="the output of bench_v4_dspark draft")
    parser.add_argument("record", type=pathlib.Path, help="the folder of bench_v4_dspark record")
    options = parser.parse_args()
    blocks = load_blocks(options.drafts)
    if not blocks:
        raise SystemExit("no block with all answers known")
    report_acceptance(blocks)
    report_confidence(blocks)
    report_sampling(blocks, options.record)


if __name__ == "__main__":
    main()
