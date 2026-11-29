# ADR-003: Faster BPE merges in the tokenizer

Date: 2026-11-15
Status: Accepted

## Context

After ADR-002 turned on the PCRE2 JIT, the tokenizer encoded 25.6 MB/s of code on one M1 Pro core, and tiktoken encoded 21.9 MB/s. The pre-split took about one third of the time. The other two thirds went to the work after the pre-split, for three reasons:

1. Each piece of text was converted to the GPT-2 "bytes to unicode" form before the vocabulary lookup, because tokenizer.json writes tokens in that form. The conversion built a new string for every piece.
2. Both lookup tables were `std::unordered_map`. Each entry is a separate heap node, and a lookup follows pointers to scattered memory.
3. Each piece that needed BPE allocated three new containers: the symbol list, the heap and a `dead` flag array.

Most pieces of normal text are one token, so reason 1 and the vocabulary lookup cost the most.

## Decision

1. `load()` converts the vocabulary from the GPT-2 form to raw bytes once. `encode()` looks up the bytes of a piece as they are. The GPT-2 form is used only while `load()` reads the merges, and in `token_id()`.
2. Two flat open-addressing tables replace `std::unordered_map` (`src/tokenizer/hash_tables.hpp`). `BytesTable` maps raw bytes to a token ID. `PairTable` maps two token IDs to a merge rank and the merged ID. The load stays at one half or less, so a lookup reads one slot in most cases.
3. One `Scratch` object holds the work buffers of one `encode()` call. All pieces reuse it, so a piece allocates no memory.
4. A piece of up to 32 bytes merges with a scan: each round finds the lowest rank by a linear search, as tiktoken does. A longer piece uses the heap, so that a 1 MiB run of one letter takes about n log n steps and not n squared.
5. A heap entry keeps the merged ID, so a merge needs no second lookup. A one-byte piece skips all lookups.
6. After the first match, the pre-split calls `pcre2_jit_match`, which skips the argument checks of `pcre2_match`. The first call still checks that the whole text is valid UTF-8.

Result on one M1 Pro core, in MB/s (see `bench/README.md`, "Tokenizer"):

| | `code` | `prose` | `mixed` |
| --- | --- | --- | --- |
| Before | 25.6 | 28.3 | 10.6 |
| After | 47.1 | 57.4 | 26.3 |
| tiktoken 0.14.0 | 22.0 | 26.7 | 14.9 |

The token IDs are the same in every step.

## Alternatives Considered

- `std::unordered_map` with heterogeneous lookup only. It removes the conversion (decision 1) and was the measured middle step, at 29.5 MB/s. The flat tables add 13% on code and 25% on English text.
- A third-party hash map such as `boost::unordered_flat_map` or `absl::flat_hash_map`. These are as fast or faster, but they add a large dependency for two small tables that never change after load. The two tables here are about 280 lines with comments.
- The linear-time BPE of GitHub's `bpe` crate. It gives the same tokens and has no quadratic case, but it needs an Aho-Corasick automaton over the whole vocabulary. Most pieces never reach BPE, because they are one token, so the gain here is small.
- A cache of recent pieces, as Hugging Face has. Most frequent pieces are already one table lookup, so a cache mostly adds a second lookup.

## Consequences

- The tokenizer is about twice as fast as tiktoken on code and English text, and 1.8 times as fast on mixed-language text.
- The pre-split now takes about half of the encode time. A hand-written pre-split for the gpt-oss pattern is the next possible gain.
- The tables use about 25 MB for gpt-oss-20b: 524,288 slots for 199,998 tokens, 1,048,576 slots for 446,189 merges, 16 bytes per slot, and 1.4 MB of token bytes.
- Two merge paths must give the same tokens. Tests compare each path with Hugging Face on 10,000 strings and with a slow reference BPE on 2,000 random pieces.
- `set_scan_limit()` exists for tests and benchmarks. Engine code does not call it.
