# Contributing to MacInfer

MacInfer welcomes bug reports, benchmark reports on different Apple silicon Macs, documentation fixes, server improvements, and new model family ports. This guide explains how to configure a development build, follow the project rules, and prepare a pull request. It covers build presets, code style, model ports, commit rules, and licensing.

## Scope and design principles

Before you start a large change, open an issue to align on the design. Every change must respect four core rules of the project:

1. Do not re-quantize weights. MacInfer runs official model weight formats as published (BF16, FP8, MXFP8, MXFP4, NVFP4) and never changes weight values during repack.
2. Support every Apple silicon Mac from the M2 family onward (ADR-081). Keep the default arm64 build target, and put features newer than the M2 behind runtime feature tests. Make sure that the M2 path continues to work.
3. Measure performance before and after your change. Include release-build numbers for both, plus the Mac chip, RAM, macOS version, and Xcode version.
4. Keep the repository clean. Never commit downloaded model weights, personal file paths, or raw multi-megabyte benchmark logs.

## AI tools

Read the [AI usage policy](AI_POLICY.md) before you contribute. It applies to external contributors. In short, add an `Assisted-by:` trailer to each commit with AI-generated content, and write your issues, pull request descriptions, and comments yourself. Do not let an AI agent post for you.

## Development setup

Install CMake 3.28 or later, Ninja (`brew install ninja`), and `uv` for the Python scripts. You need full Xcode 27 with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`) to compile `src/kernels/` into `engine.metallib`. Without full Xcode, CMake skips the Metal kernels and builds the C++ host code and CPU tests. If CMake prints "no Metal compiler found" while the Metal Toolchain is installed, run `xcrun --kill-cache` and configure again.

1. Configure and build the debug preset from the repository root:

```bash
cmake --preset debug
cmake --build --preset debug
```

2. Run the unit and host test suite:

```bash
ctest --preset debug
```

3. For benchmarks or real-model runs, build the release preset:

```bash
cmake --preset release
cmake --build --preset release
```

If a test needs real-model reference files under `tests/data/` or local model weights under `models/`, and those files are absent, the test skips. Skipped tests report what is absent, and [tests/README.md](tests/README.md) lists the command for each file.

## Code style and static analysis

MacInfer uses C++23 with Apple clang and returns errors through `std::expected`. Include internal headers by their path under `src/`, for example `"experts/slot_pool.hpp"`. Put a short comment at the top of each source file. State what the file does and which section of [docs/design.md](docs/design.md) it implements.

Format C++ changes with `.clang-format` before you commit:

```bash
python3 tools/format.py
```

Run `python3 tools/format.py --check` to run the same formatting gate that CI runs. CI uses `clang-format` 23.1.5 from PyPI. If your `clang-format` formats a file in a different way, install that version with `uv tool install clang-format==23.1.5`. Then put it first in your `PATH`.

To run `clang-tidy` on MacInfer targets during a build, configure the build with `-DMACINFER_CLANG_TIDY=ON`. The `debug` preset enables AddressSanitizer, UndefinedBehaviorSanitizer, and `-Werror`, so you must fix all warnings before you open a pull request.

## Adding a new model family

If a mixture-of-experts model ships official 4-bit or 8-bit weights, a port of it is welcome (ADR-037). Each planned family has a tracking issue with the [`model` label](https://github.com/macinfer/macinfer/issues?q=is%3Aissue%20state%3Aopen%20label%3Amodel). The tracking issue lists the stages of the port. To take a stage, comment on the tracking issue. To ask for a family that has no tracking issue, open a model family request.

Keep each model family in its own files. A new family must not change the code that other families run, so that their speed and their test results stay the same:

- Put the model code in `src/model/<family>/`. Put the kernels in new files `src/kernels/<family>_*.h`, with a parameter header of their own.
- Do not change the existing kernels or the code of another family. If a family needs a changed version of shared code, copy that code into the files of the family.
- Do not call the kernels of another family. Copy them.
- Use the shared engine code without changes, for example `src/core/`, `src/metal/`, `src/experts/`, and the BPE tokenizer.

A complete model port lands in stages, with tests at each stage:

1. Write an architecture note in the tracking issue. List the layer types, the attention, the router, the expert shapes, and the weight formats. Estimate the expert bytes that one token reads.
2. Add a CPU reference under `src/model/<family>/`. Add a fixture generator under `tools/fixtures/` that compares layer outputs against the reference code or Hugging Face `transformers`.
3. Add the model family to `src/model/family.hpp` and `src/model/family.cpp`. Add its repack layout to `tools/repack/main.cpp`, and its short name for `macinfer pull` to `src/hub/catalog.cpp`.
4. Add the Metal kernels in new files under `src/kernels/`. Register them in `src/kernels/engine.metal` and `src/kernels/CMakeLists.txt`.
5. Add the tokenizer and chat format under `src/tokenizer/`. Register the CLI commands in `src/cli/main.cpp` and the served families in `src/server/catalog.cpp`.
6. Add the upstream source and license to [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Write an Architecture Decision Record (ADR) under `docs/adr/` from [docs/adr/ADR-000-template.md](docs/adr/ADR-000-template.md). Record the release-build speed with the chip, RAM, macOS version, and Xcode version.

## Commits and pull requests

Use Conventional Commits as defined in [ADR-017](docs/adr/ADR-017-commit-messages.md).

Commit format:

- Subject line: `<type>(<scope>): <summary>`, at most 72 characters, lowercase imperative verb, no final period
- Allowed types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `chore`, `revert`, `ci`
- Allowed scopes: a folder in `src/` (`cli`, `core`, `cpu`, `experts`, `generate`, `hub`, `kernels`, `metal`, `model`, `profile`, `sampler`, `server`, `tokenizer`), a tool in `tools/` (`repack`, `golden`, `trace_sim`, `fixtures`, `prompts`), `bench`, `cmake`, `deps`, or a doc scope (`adr`, `design`, `readme`, `agents`, `contributing`, `security`)

Pull request rules:

1. In the commit body, explain why, then what. Include before and after benchmark numbers for `perf` commits and the ADR number for design changes.
2. If your change breaks old files, flags, or API routes, add `!` after the scope and include a `BREAKING CHANGE:` footer. Do not add `Co-Authored-By:` trailers.
3. Keep each pull request focused on one component or fix. Include tests in the folder under `tests/` for that component.
4. If a test fixture is absent or Metal behaves differently on your Mac, include your `macinfer device` output in the pull request.

## Licensing

MacInfer uses the [Apache License 2.0](LICENSE). Under section 5 of that license, you license each contribution under the Apache License 2.0 unless you state otherwise. If your change ports external code or adds reference data from a model checkpoint, update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) in the same commit.
