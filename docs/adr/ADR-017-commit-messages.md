# ADR-017: Commit messages follow Conventional Commits

Date: 2026-11-20
Status: Accepted

## Context

The commit subjects so far are plain sentences, for example "Read the prompt in chunks of up to 512 tokens". A subject does not show what kind of change the commit is, or which part of the engine it changes. To find every speed change, or every change to the expert store, you must read the bodies.

On 2026-11-20 the owner asked for a standard format with a type and a scope, such as `fix(<scope>): <message>`. The owner also named the types `feat`, `doc` and `chore`. Conventional Commits 1.0.0 is the common standard for this format. Its usual type list comes from the Angular project.

## Decision

1. The subject line is `<type>(<scope>): <summary>`, with 72 characters at most. The summary starts with a lowercase verb in the imperative mood. It has no period at the end.
2. The type tells what kind of change the commit is:

   | Type | Use |
   | --- | --- |
   | `feat` | A new capability: a component, a command, an option, a benchmark program |
   | `fix` | A wrong result, a crash, a leak or a failing test |
   | `perf` | A faster or smaller engine with the same output. The body gives the benchmark before and after |
   | `refactor` | Changed code with the same behavior and the same speed |
   | `test` | Tests and test references only |
   | `docs` | ADRs, the README, `docs/`, `CLAUDE.md` and other text only |
   | `build` | CMake, the presets, the toolchain and the dependencies |
   | `chore` | Other upkeep: benchmark results in git, `.gitignore`, Git LFS rules |
   | `revert` | A commit that undoes an earlier commit |

3. The scope names the part of the repository that the commit is about:
   - A folder in `src/`: `cli`, `core`, `cpu`, `experts`, `generate`, `hub`, `kernels`, `metal`, `model`, `profile`, `sampler`, `tokenizer`.
   - A tool in `tools/`: `repack`, `trace_sim`, `fixtures`, `prompts`.
   - `bench` for the benchmark programs, scripts and results.
   - `cmake` for the build files, and `deps` for `pyproject.toml` and `uv.lock`.
   - For `docs`: `adr`, `design`, `readme`, `claude`.

   A commit that changes code and its tests and its ADR takes the scope of the code. A `test` commit takes the scope of the code that it tests. If no part is the main one, the subject has no scope, for example `docs: ...`.
4. The body stays as before. It tells why, then what, with the measured numbers, and it wraps at 72 characters. It names the ADR of the decision. If the commit belongs to a milestone, the body ends with it, for example "Milestone 3.".
5. If a commit makes old files or old commands unusable, the subject gets `!` after the scope, and the body ends with a `BREAKING CHANGE:` footer. Examples are a new repack format (old repacks must be built again), a new format for profile or trace files, and a removed CLI option.
6. A commit has no other footers and no `Co-Authored-By` trailer. That is the owner's rule for all repositories.
7. If a change needs a branch, the branch name is `<type>/<short-name>` with the same types, for example `perf/prefill-chunks`. A branch name never starts with `claude/`.
8. The commits before this ADR keep their messages. The history is not rewritten.

Earlier commits in the new format, and one invented breaking change:

```
perf(model): read the prompt in chunks of up to 512 tokens
fix(experts): never let prefetch or quotas make an expert read fail
test(model): compare the whole model with transformers
chore(bench): keep the benchmark results in git
docs(claude): describe the M5 Pro as the development Mac
feat(repack)!: add a format version to experts.json
```

## Alternatives Considered

- Plain sentences, as before. They read well, but the subject does not show the kind of change or the part of the engine.
- `doc`, as the owner wrote it. Conventional Commits tools and most projects use `docs`, so the standard name wins.
- The full Angular list, with `style` and `ci`. The repository has no CI. Code gets its `.clang-format` format in the same commit as the change, so a commit for format alone does not happen. A later ADR can add these types.
- One scope per file area, for example `model/gpt_oss`. The folders in `src/` are already small, and a deeper scope makes the subjects longer.
- commitlint to enforce the format. It needs Node and npm packages in a C++ repository. A small `commit-msg` hook in shell can enforce the same rules later.

## Consequences

- `git log --oneline` shows the kind and the part of each change. `git log --grep='^perf'` lists every speed change.
- The type and the scope take up to 20 of the 72 characters, so the summaries get shorter.
- Nothing enforces the format yet. A later change can add a `commit-msg` hook.
- A new folder in `src/` or `tools/` adds a scope. The same commit adds it to the list in this ADR and in `AGENTS.md`.

## Amendments

- 2026-11-29: added the `ci` type for `.github/workflows/`, the `src/` scope `server`, the `tools/` scope `golden`, and the doc scopes `agents`, `contributing`, and `security`. `AGENTS.md` replaces `CLAUDE.md` as the public agent guide.
- 2026-12-03: added the `src/` scope `hub` for the model downloads of `macinfer pull` ([ADR-087](ADR-087-macinfer-pull.md)).
