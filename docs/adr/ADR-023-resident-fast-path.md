# ADR-023: The resident fast path runs a token as one command buffer

Date: 2026-11-21
Status: Accepted

## Context

After ADR-021 and ADR-022, the GPU runner decoded gpt-oss-20b at 64 tokens/s on the M5 Pro in a fast run. That is 83% of the measured limit. In about half of the runs, the GPU started each gated segment late, 114 to 218 µs after the CPU opened the gate. In a fast run it took about 9 µs. Decode then fell to 47 to 54 tokens/s. A higher QoS class did not help. During those runs the owner was watching a video on battery power. That can be the cause, but the clean test is postponed.

Each token had 24 hand-offs, one after each router. At each, the CPU read the router's experts and got their slots from the expert store. Then it wrote the slot addresses into the product tables of the expert kernels. When every expert is in RAM, that work needs no CPU: the slot of each expert never changes, because only a miss evicts.

## Decision

1. If the expert cache can hold every expert, the GPU runner loads all experts at open. It fills a table of their slot addresses, `expert_records[layer][expert]`.
2. A new kernel, `expert_tables`, runs after each router. It writes the gate_up and down product tables from the router's ids and that table, the same bytes that the CPU hand-off writes.
3. A token then runs as one command buffer. The CPU encodes it, submits it, polls for its end and reads the logits.
4. With a smaller cache, the runner keeps the hand-offs of ADR-021. `GpuRunnerOptions::resident` turns the fast path off, for tests.
5. On the fast path the expert store sees no acquisitions, so its cache policy and counters stay unchanged during decode. They have no work to do: nothing loads and nothing is evicted.

## Alternatives Considered

- Find the cause of the slow gate starts first. The clean test is postponed, and the fast path removes the gates whatever their cause.
- A GPU-side spin on a flag that the CPU writes, instead of the gate. The CPU's writes to the product tables then need ordering guarantees that Metal does not state for this case.
- Encode the next token while the GPU runs the current one. The next token's id comes from sampling the current logits, so that needs a gate again, but only once per token. It can come later: the one launch per token costs about 0.35 ms now.

## Consequences

`bench_decode` on the M5 Pro, gpt-oss-20b, all experts in RAM, 128 tokens:

| Version | Runs | Tokens/s | Share of 77.6 | GPU idle per token |
| --- | --- | --- | --- | --- |
| Hand-offs with gates (ADR-021, ADR-022) | fast | 64.0 to 64.4 | 83% | 0.8 ms |
| Hand-offs with gates | slow | 47 to 54 | 61 to 69% | 3.6 to 4.4 ms |
| Resident fast path | all 6 | 65.3 to 66.8 | 84 to 86% | 0.34 to 0.40 ms |

- Decode is above the 70% exit of milestone 4 in every run, also with the video and on battery.
- On the synthetic model, the fast path gives the hand-off path's logits bit for bit, and the expert tables match the hand-off's bytes. `p32.txt` still gives the golden answer. The prompt goes faster too, because it also runs one token per pass: 64 tokens/s instead of 31.
- Opening the runner takes about 1 s more: it reads every expert from the SSD at the start.
- A cache that cannot hold every expert still needs the gates, for example on a 16 GB Mac. Decode there still depends on how fast the GPU starts a gated segment.
