# ADR-071: The Apache License 2.0 for the public release

Date: 2026-11-27
Status: Accepted

## Context

The owner will publish MacInfer on GitHub. Without a license, other people can read the code, but they have no right to use, change or share it.

MacInfer uses the work of other projects, and each one has its own license:

- The Inkling-2-Mini port follows the `inkling2_loop` code of Hugging Face transformers v5.24.1 (ADR-066). That code has the Apache License 2.0.
- The DeepSeek-V4 port and its fixture script follow DeepSeek's reference code, which comes with the checkpoint (ADR-042). That code has the MIT License. The fixture script also takes helpers from mini-infer, a project of the same author, with the MIT License.
- `tests/data/` holds values that three models computed with their real weights: DeepSeek-V4-Flash-0731 (MIT), gpt-oss-20b (Apache 2.0) and Inkling-2-Mini (Apache 2.0, with the acceptable use policy of Thinking Machines). The files hold no weights.
- CMake downloads metal-cpp (Apache 2.0), nlohmann/json (MIT), PCRE2 (BSD-3-Clause), cpp-httplib (MIT) and GoogleTest (BSD-3-Clause). None of them is in the repository.

None of these licenses is copyleft (a license that makes derived work use the same license). So none of them sets the license of MacInfer.

## Decision

1. MacInfer uses the Apache License 2.0. `LICENSE` holds the official text without a change.
2. `THIRD_PARTY_NOTICES.md` names each ported source, each model behind `tests/data/` and each build dependency, with its license. It also holds the MIT text of DeepSeek, because that license asks that its notice go with each copy.
3. The README has a License section that points to both files.
4. Tracked files hold no personal details of the author. A home path is written as `~/...`, for example in a benchmark log.

## Alternatives Considered

- The MIT License. It is shorter, and mini-infer and DeepSeek's code use it. But the Inkling-2-Mini port follows Apache 2.0 code, so that part keeps the Apache terms, and the repository has two licenses in practice. The MIT License also gives no patent grant.
- MIT or Apache 2.0 at the user's choice (a dual license). The Inkling-2-Mini port cannot be offered under the MIT License alone, so the choice is not real for every file.
- No license. Other people can read the code but not use it. That works against a public learning project.
- A copyleft license, for example the GPL. No source asks for it, and it limits who can use the engine.

## Consequences

- Anyone can use, change and share MacInfer, also in a closed product. They must keep `LICENSE` and the notices, and mark the files that they change.
- The Apache License 2.0 has a patent grant: each contributor gives a license to the patents that their contribution uses.
- A contribution to the project is under the Apache License 2.0, unless its author says otherwise (section 5 of the license).
- A new port or a new source of test data adds its entry to `THIRD_PARTY_NOTICES.md` in the same commit.
- A binary release must also include the notices of the libraries that it links. A later ADR decides binary releases.
- The use of Inkling-2-Mini also follows the acceptable use policy of Thinking Machines.
