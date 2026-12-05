# MacInfer agent guide

MacInfer is a C++23 and Metal 4 inference engine for mixture-of-experts language models on Apple silicon. A mixture-of-experts model splits each feed-forward layer into specialist subnetworks (experts) and activates only a few per token. MacInfer keeps hot experts in RAM and streams cold experts from the SSD. Read [docs/design.md](docs/design.md) for the architecture and [CONTRIBUTING.md](CONTRIBUTING.md) for the contributor rules.

## Build and test

Run these commands from the repository root:

```bash
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

Three CMake presets exist. The `debug` preset enables sanitizers and treats compiler warnings as errors. The `release` preset builds for benchmarks and daily runs, and `profile` adds symbols for Instruments. If CMake finds no Metal compiler, it skips `src/kernels/` and builds the C++ targets only.

For Python scripts that need NumPy, PyTorch, or `transformers`, install dependencies with `uv sync`. Then run those scripts with `uv run tools/...`. Standard-library scripts (`tools/format.py`, `tools/run_host_tests.py`, and `tools/fetch_test_data.py`) run directly with `python3 tools/...`.

## Code rules

1. Write C++23 for Apple clang. Return errors through `std::expected`. Format C++ files with `python3 tools/format.py`.
2. Add every engine source file to the single static library `macinfer_engine` with `target_sources` in its folder `CMakeLists.txt`.
3. Include internal headers by their path under `src/`, for example `"experts/slot_pool.hpp"`.
4. Add a comment at the top of each source file. State what the file does and which section of `docs/design.md` it implements. Write inline comments to explain why, not what.
5. Make sure that every Apple API name matches the installed macOS SDK headers before you use it.
6. Never re-quantize model weights. The repack tool copies official checkpoint bytes and keeps weight values unchanged.
7. Support every Apple silicon Mac from the M2 family onward (ADR-081). Keep the default arm64 build target. Guard features newer than the M2 behind runtime feature tests, and never hardcode a single machine measurement.

## Testing, benchmarks, and decisions

1. Include tests for each component in its folder under `tests/`.
2. Measure performance with a release build before and after your change. Record both numbers, the chip, RAM, macOS version, and Xcode version.
3. Record each architectural decision in a numbered Architecture Decision Record (ADR) under `docs/adr/`. Copy `docs/adr/ADR-000-template.md` as the template.
4. If you port external code or add model reference data, update `THIRD_PARTY_NOTICES.md`. Include the source and license in the same commit.
5. Write English prose, comments, docstrings, and documentation in plain, direct sentences without em dashes.

## AI usage policy

Read [AI_POLICY.md](AI_POLICY.md). If the person who runs you is not in the macinfer organization on GitHub, follow these rules:

1. Do not open issues or pull requests, and do not post comments or reviews. Give your work to the person who runs you.
2. Add an `Assisted-by:` trailer with the name of your tool to each commit that you write.
3. Tell the person that the issue text, the pull request description, and the comments must be in their own words.

## Commits and branches

Follow Conventional Commits as defined in `docs/adr/ADR-017-commit-messages.md`.

Commit format:

- Subject: `<type>(<scope>): <summary>`, at most 72 characters, lowercase imperative verb, no final period
- Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `chore`, `revert`, `ci`
- Scopes: a folder in `src/` (`cli`, `core`, `cpu`, `experts`, `generate`, `hub`, `kernels`, `metal`, `model`, `profile`, `sampler`, `server`, `tokenizer`), a tool in `tools/` (`repack`, `golden`, `trace_sim`, `fixtures`, `prompts`), `bench`, `cmake`, `deps`, or a doc scope (`adr`, `design`, `readme`, `agents`, `contributing`, `security`)

Commit rules:

1. If no single folder is primary, omit the scope.
2. In the body, explain why, then what, with measured numbers and the ADR number when relevant.
3. If old repacks, profile files, CLI flags, or API routes fail, add `!` after the scope. End the body with a `BREAKING CHANGE:` footer.
4. Name branches `<type>/<short-name>`, for example `perf/v4-prefill`. Never add `Co-Authored-By:` trailers.
