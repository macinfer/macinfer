# ADR-061: Prompt reuse between requests: state copies, checkpoints, a parked conversation and SSD slots

Date: 2026-11-24
Status: Accepted

## Context

A client of the Messages API sends the whole conversation with every request. Most of a prompt is the prompt of the request before, so a server that reads all of it each time wastes most of its time. For example, the first request of a DeepSeek Harness (dsh) session holds about 8,700 DeepSeek-V4 tokens before the user's message. On the M5 Pro a prompt pass of 2,048 tokens takes about 10.4 s (ADR-053), so a full read takes about 50 s.

`macinfer chat` (ADR-055) keeps the model's state between turns and reads only the new tokens. That covers a prompt that goes on after the tokens that the model holds. A server also sees prompts that leave that path:

- A client retries a request, or changes its last message.
- A client rewrites its history, for example when it compacts a long conversation. The system prompt and the tools stay the same.
- A client sends a short request of another conversation, for example dsh's title request next to the first request of a session.
- A client runs several conversations: a main one and its sub-agents.
- The app that starts the server quits, and the server stops with it.

DeepSeek-V4 keeps two kinds of state per sequence:

- Entries: each compressor writes one entry for each block of `ratio` positions, once, when the read of the block's last position closes it. A later read never changes it. They take about 13.4 KiB per position on V4-Flash.
- The rolling state: the window ring and each compressor's open block. Every token writes over it in place. It takes 22.4 MiB on V4-Flash, for any length.

One more fact shaped the design. ADR-057 says that a prompt keeps the exact router, and that only decode adds the cache bonus. But `prompt()` read a piece of fewer than 16 tokens, or a piece without a slot loan, through the decode path, which added the bonus. Then the state after a prompt depended on what the expert cache held, not only on the tokens.

## Decision

1. Every prompt token uses the exact router. `run_token()` takes the bonus of its token: decode passes the cache bonus, and the token-by-token path of `prompt()` passes 0. So the state after a prompt depends only on its tokens, and a copy of it fits any later request with the same tokens.
2. The runner offers copies of its state (`generate/model_state.hpp`): `save_rolling()` and `restore_rolling()`, and copies of the entries of the blocks that a range of positions writes. A copy of the rolling state, taken between two calls, takes the runner back to that position. The entries before it stay in the runner's buffers, and reading on writes the entries after it again.
3. `generate/prefix_state.hpp` keeps the tokens that the model holds and up to 4 checkpoints, each a copy of the rolling state. A request takes the best of four plans:
   - Read only the tokens after the held ones.
   - Answer a retry from the checkpoint at the prompt's end, with no read.
   - Go back to the last checkpoint on the shared path, and read from there.
   - Start at position 0.

   The checkpoints go at:
   - The end of the last read piece at or before `base`, the end of the system prompt and the tools. A read cut exactly at `base` costs one more prompt pass.
   - The end of each prompt, with the last token's logits, so a retry reads nothing.
   - The end of each answer that no stop sequence cut, where the client's next message starts.
4. When the model goes back to a position and reads other tokens, every checkpoint after that position goes. So all checkpoints lie on the path of the held tokens. Over the limit, the second oldest goes: the oldest is usually the one near `base`, and the newest serve retries. A failed read resets everything. `--checkpoints N` sets the limit, and 0 turns them off.
5. One more conversation can wait in RAM, the parked one:
   - A request that keeps less than half of the live conversation parks it: its tokens, its checkpoints and a copy of its rolling state.
   - Its entries stay in the model's buffers. Before each read and decode step, the chunks of 2,048 positions that the step will write go into a copy first (copy on write).
   - A request that the parked conversation serves better than the live one swaps the two.
   - `--park-mb` caps its RAM (1024 by default, 0 parks none).
6. Behind RAM, `generate/state_slots.hpp` keeps conversations on the SSD, one file each: the tokens, the checkpoints, the rolling state and the entries in chunks of 2,048 positions.
   - A conversation goes into a slot when a newer one takes the parked place, when it grows past `--park-mb`, and when the server stops.
   - A request takes the best of the live conversation, the parked one and every slot. A slot that wins is loaded after the live conversation goes aside. A restore at position w reads only the chunks below w.
   - The folder is `--slot-dir` (default `~/Library/Caches/macinfer/slots`), in a subfolder whose name hashes `config.json`, the size and time of each repack file, and the format version. So a slot never goes into other weights.
   - Over `--slot-gb` (8 by default, 0 for none), the least recently used slot goes. A file's time is its last use, so the order lasts across server runs.
   - A save writes the whole file under a temporary name, then renames it. A slot error never fails a request: the server prints it and reads the conversation again.

## Alternatives Considered

- Read the whole prompt with each request. A dsh session then waits about 50 s at every step.
- Reuse only a prompt that goes on after the held tokens, as `macinfer chat` and the first server step did. A retry, a changed tool result or a title request then reads everything again.
- Copy the whole state at each checkpoint. The entries of 8,700 tokens take about 114 MiB. The rolling state alone takes 22.4 MiB, because the entries before the checkpoint are still in the buffers.
- Keep several conversations in RAM. The entries of 65,536 positions take about 0.9 GB, and the RAM of a 24 GB Mac goes to the expert cache. One parked conversation costs only the chunks that the other requests write over, and the SSD holds the rest.
- Append to a slot file instead of writing it again, as the plan said. An append that a crash cuts needs its own tests for a half-written file. A rename gives that for free. A save of a 3,022-token conversation is about 136 MB, and the stop of the server writes all slots in well under a second.
- Prompts with the cache bonus. A prompt pass reads most experts once in any case (ADR-057), and the bonus made the state depend on the cache.

## Consequences

The runs used the M5 Pro on 2026-11-24, with Xcode 27.3 beta 2, the release build, the exact router and greedy answers.

- The router fix changes no decode token. `bench_v4_decode` (4 GB cache, bonus 0.32, 64 tokens) decoded 7.37 tokens/s before and 7.38 after, with the same 64 ids. `ShortPromptsKeepTheExactRouter` fails before the fix and passes after it.
- The state copies add nothing to the token path. `bench_v4_decode` (4 GB cache, exact router, 64 tokens), three runs each: 5.71, 5.67 and 5.73 tokens/s before, 5.36, 5.47 and 5.73 after, with the same 64 ids.
- `RestoredStateGivesTheSameBits` reads a head and saves the state. It reads other tokens that wrap the window and end blocks of every ratio. Then it restores the state, fills all later entries with NaN, and reads the rest. Every logit and entry has the bits of a straight run. The small model runs 27 cases, and the real one 70 + 40 tokens with 8 decode steps. Raw rolling bytes can differ, because a pass leaves the open block's unwritten rows as they were, and no step reads them.
- Checkpoints, on a server request:
  - A retry of a 310-token tool prompt reads nothing and gives the same answer.
  - A changed tool result goes back to the answer's end: 359 tokens reused, 13 read in 4.9 s, against 11.1 s for a fresh read.
  - A new question after a 3,022-token system prompt reuses 2,048 tokens and reads 974 in 14.6 s, against 26.7 s.
- The parked conversation, with a title request like dsh's (71 tokens) between two turns:
  - A 310-token tool conversation reused 359 tokens and read 13 in 6.6 s, against 11.5 s fresh.
  - A 3,022-token conversation reused 3,049 and read 12 in 7.5 to 9.4 s, against 23.3 s fresh.
  - The title's retry read nothing.
- The SSD slots:
  - A 3,022-token conversation that went to its slot came back for its next turn: 3,049 reused, 12 read, 6.6 s against 23.3 s fresh.
  - The server stopped in 0.61 s and wrote 284 MB of slots.
  - After a restart, retries read nothing, and a new question after the same system prompt reused 2,048 tokens.
- Each go-back, swap and slot load gave the answer of the same turn on the held path. A fresh read of the whole prompt can give another greedy answer. It reads the earlier answer in a prompt pass instead of token by token. Then the products add in another order, and a near tie can flip (ADR-053). That is true of any reuse.
- Tests: a property test sends 6,000 random requests (retries, edits, rewrites, cancels, failed reads) to a fake model, with parks, swaps, slot loads and restarts. After each request the state must hold that request's tokens. On the small model, two tests interleave conversations through RAM and through the SSD, with a restart that fills the entries with NaN. Each one gets the bits of each conversation alone.
- The entries of a parked conversation cost RAM only where other requests write over them: about 35 MB for a title request.
- The M1 Pro was not measured.
