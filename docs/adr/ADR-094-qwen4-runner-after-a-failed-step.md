# ADR-094: The Qwen 4 runner starts clean after a failed GPU step

Date: 2026-12-05
Status: Accepted

## Context

The first runs of `macinfer serve` with Qwen 4 found three faults that only a server shows:

- A reset cleared the attention caches. A parked conversation keeps its entries there (`generate/prefix_state.hpp`), so it came back with empty caches.
- When RAM was short, the first command buffer after a load took more than the 10 s wait limit. Metal made the whole residency set resident for it.
- After a wait timed out, the GPU still ran the work that the CPU gave up on. That work wrote into the buffers of the next request.

## Decision

1. `reset()` clears only the rolling state and keeps the entries, as the Inkling-2-Mini runner does. The load clears the entries once.
2. The load runs one empty kernel with a 120 s limit, as the other runners do (ADR-056). The memory watch starts after it.
3. After a failed step, the next call opens every gate and waits up to 60 s for all GPU work. Then it gives back the slots of a failed pass and clears the state. The command queue stays.
4. A timeout message names the GPU's own error and the number of finished command buffers.

## Alternatives Considered

- Make a new command queue after a timeout. In the failed runs, the queue went on and later command buffers finished. The expert store also counts on the queue's timeline values.
- Give the slots of a failed pass back after a fixed wait. The GPU can still write into them and spoil the experts that load there next.

## Consequences

The numbers come from the M5 Pro (24 GB), macOS 27.2.1, Xcode 27.3 beta 2 and the release build.

- The same greedy request gave "391" fresh, after a parked conversation, and from a saved slot after a restart. Before the fix, the parked case gave "17 x 17 = 289".
- A test made a real prompt pass fail at layer 10. The next pass gave the same logits, bit for bit.
- Not known yet: whether the DeepSeek-V4 and Inkling-2-Mini runners need the same recovery.
