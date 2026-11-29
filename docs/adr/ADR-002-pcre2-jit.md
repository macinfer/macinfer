# ADR-002: PCRE2 JIT for the tokenizer pre-split

Date: 2026-11-15
Status: Accepted

## Context

The tokenizer cuts text into pieces with the gpt-oss regex before BPE runs. PCRE2 runs this regex. PCRE2 can compile a pattern to machine code with its JIT. The PCRE2 CMake option `PCRE2_SUPPORT_JIT` adds the JIT to the build, and this option is off by default.

The first MacInfer build did not set the option. `pcre2_jit_compile` failed with no message, and every match ran in the PCRE2 interpreter. The comment in `src/tokenizer/pre_split.hpp` said that the JIT was in use.

Measurements on the M1 Pro, one thread (see `bench/README.md`, "Tokenizer"):

| Build | Pre-split, `code` set | Encode, `code` set | Encode, `prose` set |
| --- | --- | --- | --- |
| Interpreter | 15.7 MB/s | 11.0 MB/s | 12.7 MB/s |
| JIT | 82.2 MB/s | 25.6 MB/s | 28.3 MB/s |
| tiktoken 0.14.0, for comparison | | 21.9 MB/s | 26.7 MB/s |

The token IDs are the same in both builds.

## Decision

1. `cmake/dependencies.cmake` sets `PCRE2_SUPPORT_JIT` on.
2. If the JIT compile fails, `PreSplitter::create` logs a warning. The tokenizer still works, through the interpreter.
3. `PreSplitter::jit()` tells whether the pattern runs as JIT code. If it does not, two tests fail: one with a small pattern, one with the gpt-oss pattern.
4. A test encodes 1 MiB runs of one kind of character (letters, spaces, newlines, digits, punctuation, Japanese). These are the inputs most likely to fill the 32 KiB JIT stack. All of them pass with the default stack, so MacInfer gives the JIT no larger stack.

## Alternatives Considered

- Keep the interpreter. Encoding a 10,000-token prompt takes 3.3 ms instead of 1.4 ms, which is small next to prefill. Rejected, because the fix is one line and the comment in the code promised the JIT.
- Write the pre-split by hand for the gpt-oss pattern, as llama.cpp does for some models. This is faster than any regex engine, but every new model pattern needs new code, and the code can drift from the pattern. Rejected for now.
- Use a different regex engine. `std::regex` has no Unicode classes such as `\p{L}`. Rejected.

## Consequences

- The tokenizer is now about as fast as tiktoken on code and English text, and slower on mixed-language text.
- JIT code needs memory that is writable and then executable. A MacInfer program signed with the hardened runtime needs the `com.apple.security.cs.allow-jit` entitlement. Without it, the JIT fails and the warning from decision 2 appears. Today the programs are not signed with the hardened runtime.
- After the JIT, the BPE merges take about two thirds of the encode time. A later change can speed them up. `bench/README.md` lists the options.
