# ADR-040: The GPU runner reads a prompt in passes of 2,048 tokens

Date: 2026-11-21
Status: Accepted

## Context

A prompt pass runs every layer once for all its tokens (ADR-016, ADR-031). In each layer the pass needs almost every expert. With a cache that holds every expert, that costs nothing. With a smaller cache, each pass loads most experts from the SSD again. Since ADR-016 a pass held up to 512 tokens, so an 8,192-token prompt loaded the experts 16 times.

mlx-lm reads a prompt in steps of 2,048 tokens. On 2026-11-21 the owner asked about larger passes, and chose to raise the default after the measurements below.

## Decision

1. The GPU runner reads a prompt in passes of up to 2,048 tokens by default (`GpuRunnerOptions::prefill_chunk`). `macinfer generate --prefill-chunk` and `bench_prefill --chunk` still set it, and `macinfer plan --chunk` shows 2,048 by default.
2. The CPU runner keeps passes of 512 tokens. From 64 tokens per pass on, the CPU math limits its prompt work (ADR-016). On a 16 GB Mac its buffers compete with the expert cache. `RunnerOptions::prefill_chunk = 0` means the default of the runner.
3. The automatic expert cache leaves room for the work buffers of the runner. `load_model()` now builds the plan before it opens the expert store, and `ModelLoadOptions::workspace_bytes` asks the runner how many bytes its buffers take. The GPU runner gets that number from the same list that `create_buffers()` allocates. Before, the buffers lived in the 1 GiB margin. Passes of 2,048 tokens take most of that margin.

## Alternatives Considered

- Passes of 4,096 tokens. With the 2 GB cache they were 20% faster again, and with every expert in RAM about 3%. They need about 1.4 GB more than passes of 512, more than twice the cost of 2,048.
- A pass size that the engine picks from the free memory. The right size depends on the model and on the cache size. Milestone 8 measures it on DeepSeek-V4-Flash first.
- Keep 512 and let the user raise it. Most users keep the default, and the gain is large exactly where the engine aims: models larger than RAM.

## Consequences

Measured on 2026-11-21 on the M5 Pro with gpt-oss-20b and Xcode 27.3 beta 2, on the power adapter. `bench_prefill` read an 8,192-token prompt from `p8192.txt`, with one or two runs for each size:

| Pass size | Every expert in RAM | 2 GB expert cache | Peak memory with the 2 GB cache |
| --- | --- | --- | --- |
| 512 | 4.35 s, 1,883 tokens/s | 15.5 s, 528 tokens/s | 6.37 GB |
| 1,024 | 4.18 s, 1,958 tokens/s | 10.4 s, 786 tokens/s | 6.57 GB |
| 2,048 | 3.95 s, 2,076 tokens/s | 6.55 s, 1,251 tokens/s | 6.96 GB |
| 4,096 | 3.83 s, 2,141 tokens/s | 5.26 s, 1,559 tokens/s | 7.74 GB |

With the 2 GB cache, the GPU work is about 4 s at every size. The rest of each time is the wait for the SSD.

With every expert in RAM, the new default gives these prompt speeds, best of 3 runs. The run at 8,192 tokens was faster than the run in the first table:

| Prompt | Passes of 512 (ADR-039) | Passes of 2,048 | llama.cpp (ADR-035) | MLX (ADR-035) |
| --- | --- | --- | --- | --- |
| 1,024 tokens | 2,482 tokens/s | 2,784 tokens/s | 2,129 | 3,163 |
| 2,048 tokens | 2,388 tokens/s | 2,804 tokens/s | | |
| 8,192 tokens | 1,896 tokens/s | 2,179 tokens/s | 1,903 | 3,239 |

- MacInfer now reads prompts of every measured size faster than llama.cpp. MLX stays 1.1 to 1.5 times faster. Its attention computes in BF16, where MacInfer keeps float32 scores.
- With a cache smaller than the model, a long prompt reads 2.4 times as fast. For DeepSeek-V4-Flash, one load of its experts is about 150 GB, so the gain there is larger.
- Decode does not change: 67.8 tokens/s with every expert in RAM. The greedy answer of `p32.txt` is still the golden one.
- The buffers of a 2,048-token pass take about 0.6 GB more than those of a 512-token pass. The sliding-window ring of the KV cache grows from 640 to 2,176 rows.
- With `generate` on the M5 Pro, the automatic cache still holds every expert of gpt-oss-20b.
