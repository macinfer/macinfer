# ADR-021: Short hand-offs between decode segments

Date: 2026-11-21
Status: Accepted

## Context

Milestone 4 asks that decode reach 70% of the RAM bandwidth limit. For gpt-oss-20b on the M5 Pro, the limit is 77.6 tokens/s at the measured 287.8 GB/s (ADR-001), so the target is about 54 tokens/s.

The simple GPU runner (ADR-020) decoded 44.5 to 44.7 tokens/s with all experts in RAM. `bench_decode` showed that the kernels were not the main loss. While the GPU was busy, they read 223 GB/s, 77% of the limit. But the GPU was idle for 5.7 ms of each 22.4 ms token, about 230 µs at each of the 25 hand-offs between segments. The runner's new counters split one gap into its parts:

| Part | Time per segment |
| --- | --- |
| The CPU wakes up after the GPU ends a segment: the commit feedback arrives late | 108 µs |
| The GPU starts a new command buffer after its commit | 93 µs, up to 250 µs |
| The CPU encodes the next segment | 20 µs |
| The hand-off: experts to slots, product tables | 2 µs |

## Decision

1. The CPU polls the queue's timeline event to see the end of a segment (`CommandQueue::wait_polling`), for up to 20 ms, and then sleeps. The commit feedback still brings the GPU times and any error later. The runner reads them from the queue's log at the end of each pass. So a GPU error shows at the end of that pass or of the next one.
2. The runner encodes segment s + 1 while the GPU runs segment s, and submits it at once behind a gate (`CommandQueue::submit_gated`). The gate is a queue-level wait on a shared event. After the hand-off of segment s, the CPU sets the event to the gate's value. The GPU then starts segment s + 1 without the delay of a new commit.
3. The gate opens on every path, an error path too, so that a submitted segment always runs and the queue never blocks.
4. The parameter arena holds the parameters of all segments of a token, because two segments are encoded at a time. It resets at the start of each pass, after the last pass waited for its last segment.
5. The launch counter of a segment now starts at its commit or at the opening of its gate, whichever lets the GPU start it. It ends at the GPU's start of the segment.

## Alternatives Considered

- Encode all 25 segments of a token at the start, each behind its own gate. It saves the encoding of later segments too, but the encoding is already off the critical path with one segment ahead.
- If every expert is in RAM, read the router's choice on the GPU and skip the hand-off: one command buffer per token. It removes the gaps entirely, but it needs a GPU table of the expert slots, kept in step with the store. It stays on the speed roadmap as the hit-only fast path.
- A blocking wait on the event (`waitUntilSignaledValue`). It sleeps like the feedback wait and wakes up as late.

## Consequences

`bench_decode` on the M5 Pro, gpt-oss-20b, all experts in RAM, 128 tokens, three runs each:

| Version | Tokens/s | Share of 77.6 | GPU idle per token | Gap per segment |
| --- | --- | --- | --- | --- |
| Simple runner (ADR-020) | 44.5 to 44.7 | 57% | 5.7 ms | 230 µs |
| With polling | 47.6 to 49.3 | 61 to 64% | 3.5 ms | 140 µs |
| With polling and the gate | 56.5 to 57.6 | 73 to 74% | 0.8 ms | 33 µs |

- Decode passes the 70% exit of milestone 4 on this Mac and model.
- One CPU core spins during each segment, about 0.7 ms per segment at this speed. That costs power during decode.
- The kernels now set the speed: the GPU is busy 16.6 ms per token, at 77% of the limit. Faster matrix-vector kernels are the next lever.
- The gap that is left, 33 µs per segment, is the wake-up (16 µs), the start after the gate (10 µs) and the hand-off. The hit-only fast path is the way to remove it.
