## Summary

Explain why you need this change and what it does. Link any related issue or Architecture Decision Record (ADR). Include any constraints or assumptions.

## AI use

External contributors: name the AI tools that you used and the part of the work that they did, or write "None". Read the [AI usage policy](https://github.com/macinfer/macinfer/blob/main/AI_POLICY.md).

## Testing

- [ ] `cmake --build --preset debug` succeeds with zero warnings
- [ ] `ctest --preset debug` passes (state which GPU or real-model tests ran or skipped)
- [ ] You formatted changed C++ files with `python3 tools/format.py`
- [ ] You added or updated tests in `tests/`
- [ ] If you ported external code or added model reference data, you updated `THIRD_PARTY_NOTICES.md`
- [ ] If you changed architecture, formats, or defaults, you added an ADR in `docs/adr/`

## Hardware and benchmarks

Fill in these fields for `perf` changes or Metal kernel changes. Run the benchmark with the `release` preset. Skip this section for changes that do not affect performance.

- Machine: chip, RAM, SSD
- macOS and Xcode versions:
- Command run (`release` preset):
- Before:
- After:
