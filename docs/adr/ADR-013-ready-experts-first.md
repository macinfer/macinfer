# ADR-013: Compute the experts that are in RAM while the others load

Date: 2026-11-16
Status: Accepted

## Context

After ADR-012, a decode step of `p32.txt` took about 55 ms of compute and 37 ms of expert wait. That is on the M1 Pro, with a 4 GB expert cache. `ExpertStore::acquire()` waited until all of a layer's experts were in RAM, and only then did the runner start any of them. A token still has about 7 misses, and about 5 guesses that a step needs while they still load. So roughly half the layers wait for one expert while three others are already in RAM.

The expert math is about 1 ms per layer, so overlapping it with the wait can save at most about 26 ms per token.

## Decision

1. `ExpertStore` gets `acquire()` in two halves. `begin_acquire()` marks the hits, cancels wrong guesses, starts the misses and returns at once: the slot of each expert, and which experts still load. `wait_any()` blocks until at least one more expert is ready, and returns which ones. `acquire()` stays, as the two halves in a row.
2. While an acquisition is open, the store refuses a second one, and `prefetch()` does nothing. A slot whose read has just ended cannot be evicted before `wait_any()` marks it in use.
3. The CPU runner runs a layer's gate_up, SwiGLU and down steps as one block. It computes the experts that are in RAM as one batch, then waits for the next group to arrive, and computes that group. The weighted sum of the expert outputs always runs in the router's order. So the results are the same bit for bit, in whatever order the experts arrive.
4. A wait inside a segment counts as expert wait, not as compute. The profile adds it to the segment that handed off the layer.

Runs of `p32.txt` and the Italian story of ADR-012, cold file cache, the binary before and after alternating:

| Prompt | Version | Prefill tokens/s | Decode tokens/s | Compute ms/token | Expert wait ms/token |
| --- | --- | --- | --- | --- | --- |
| `p32.txt`, 256 new tokens | All experts first (before) | 10.3 and 10.4 | 10.7 and 10.6 | 54.3 and 55.7 | 37.9 and 37.2 |
| | Ready experts first (now) | 10.6 and 11.0 | 11.0 and 11.4 | 58.0 and 57.2 | 32.1 and 29.6 |
| Italian story, 384 new tokens | All experts first (before) | 11.2 | 14.3 | 53.6 | 15.2 |
| | Ready experts first (now) | 12.1 | 14.5 | 56.6 | 10.4 |

The answers are the same, byte for byte. The reads are the same within 0.5%.

## Alternatives Considered

- Wait for all experts, as before. It is simpler, but the CPU stands still while three of four experts are ready.
- One batch per expert as it arrives. It overlaps most, but it gives up the one-loop batches of ADR-007. In ADR-007, one call per expert cost about 10 ms more per token than one call per layer. Not tried.
- Start the next layer's attention during the wait. Attention needs the expert output of this layer, so it cannot start.

## Consequences

- Decode is about 5% faster on `p32.txt` and about 1% on the Italian story. Prefill is 3 to 8% faster. The expert wait drops by 17 to 32%.
- Compute rises by about 3 ms per token, because a layer with a late expert runs two or three smaller batches instead of one. The net gain is therefore about half of the wait that the overlap removes.
- The GPU runner needs the same pattern: encode the work of the experts in RAM first, and the work of the late ones in a later command buffer. `begin_acquire()` and `wait_any()` give it the pieces.
- A new test checks the two halves. Misses still load after `begin_acquire()`, and the store takes one acquisition at a time. Prefetch does nothing during it, and `wait_any()` hands out each expert as its read ends.
