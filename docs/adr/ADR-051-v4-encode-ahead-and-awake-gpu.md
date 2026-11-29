# ADR-051: The V4 runner encodes ahead and keeps the GPU awake during expert waits

Date: 2026-11-23
Status: Accepted

## Context

After ADR-049, a DeepSeek-V4-Flash token takes about 140 ms with an 8 GB expert cache on the M5 Pro on the adapter. The GPU is busy for about 52 ms of it. It is idle for about 88 ms between the 44 command buffers of the token. The expert waits take 72 ms of that idle time. The other 16 ms were not explained.

New counters in the runner's profile split each gap between two command buffers into parts, as ADR-021 did for gpt-oss. On the old path, with an 8 GB cache, per token:

| Part | Per token |
| --- | --- |
| The hand-off waits for expert reads | 72 ms |
| The GPU starts the next command buffer after its commit (the launch) | 14.5 to 14.9 ms |
| The CPU wakes up after the GPU ends a command buffer | 2.5 to 2.6 ms |
| The CPU encodes the next command buffer | 0.7 ms |
| The rest of the hand-off | 0.6 ms |

A trace of each command buffer showed two kinds of launch. Most take about 60 µs. After an expert wait of a millisecond or more, many take about 360 µs. In one token, 16 of the 44 launches were slow. When the GPU idles, it probably lowers its clocks or powers down. It then needs about 0.3 ms to come back.

## Decision

1. While the GPU runs command buffer L, the runner encodes command buffer L + 1. It submits it at once behind a gate, as the gpt-oss runner does (ADR-021). The CPU opens the gate after the hand-off of layer L. This works because the work of each command buffer depends only on the position of the token. The hand-off writes the slots of the experts into a buffer, and the encoded work only names that buffer.
2. While a hand-off waits for expert reads, the runner sends the GPU an empty kernel on a second command queue each time a read ends. The kernel is `add` with a count of 0, which writes nothing. Its arguments come from a buffer of zeros, not from the parameter arena, because the next token resets the arena.
3. The empty kernels run only while a command buffer waits at its gate. Without such a command buffer, they made the next command buffer start about 90 ms late.
4. The CPU still polls a command buffer for 200 µs before it sleeps.
5. `GpuRunnerOptions::encode_ahead` and `keep_gpu_awake` are on by default. `bench_v4_decode --no-encode-ahead` and `--gpu-may-sleep` turn them off, for comparisons. The bench prints the parts of the gaps and the number of empty kernels per token.
6. With `kernel_times`, the timestamp heap has two halves: one for the running command buffer, one for the command buffer encoded ahead.

## Alternatives Considered

- Encode ahead alone. The encoding takes about 20 µs per command buffer, and the gate starts a command buffer faster than a commit. The gain was 1 to 2%, inside the noise of these runs.
- The empty kernels on the main queue, without encode ahead. They run at once, because no command buffer waits in the queue. But a commit still launches more slowly than a gate: 9.4 to 11.0 ms of launches per token, and 137.8 to 140.3 ms per token. The second queue with encode ahead gave 135.3 to 137.5 ms in the same session.
- The empty kernels on a second queue, without encode ahead. Each command buffer after an expert wait then started about 93 ms late, and a token took 3.9 to 4.7 s. Metal documents nothing about this. With a command buffer waiting at its gate on the main queue, the launches stay at about 60 µs. So the runner sends the kernels only in that state.
- A longer poll, 2 ms instead of 200 µs. The CPU then sees the end of a command buffer sooner, and the wake-ups fell from 2.2 to 1.2 ms per token. But the GPU's busy time rose from 49 ms to 71 to 74 ms per token. A token took 149 to 151 ms instead of 132 ms. CPU and GPU probably share one power budget, so a spinning core slows the GPU.
- Run each expert as soon as its read ends. Then the GPU works during the waits instead of idling. But each expert needs its own command buffer and gate, and each launch costs about 60 µs. Not tried.

## Consequences

The runs used the M5 Pro on the adapter on 2026-11-23, with Xcode 27.3 beta 2 and the release build. The cache had the quotas per layer of ADR-012, and prefetch made 4 guesses (ADR-049). The prompt has 64 tokens, and the run generates 64 tokens greedily. Each column gives the time per token, two rounds:

| Cache | Old path | Encode ahead | Encode ahead and empty kernels |
| --- | --- | --- | --- |
| 8 GB | 144.1 / 144.7 ms (6.94 / 6.91 tokens/s) | 143.1 / 141.4 ms (6.99 / 7.07 tokens/s) | 131.9 / 134.0 ms (7.58 / 7.46 tokens/s) |
| 4 GB | 189.7 / 198.8 ms (5.27 / 5.03 tokens/s) | 186.8 ms (5.35 tokens/s) | 174.3 / 174.3 ms (5.73 / 5.73 tokens/s) |

- Encode ahead with the empty kernels decodes 1.08 times as fast with 8 GB, and 1.09 to 1.14 times as fast with 4 GB.
- With 8 GB, the launches fall from 14.5 to 14.9 ms per token to 3.0 ms. The GPU also runs faster: its busy time falls from 53 ms to 49 to 52 ms per token, because it starts fewer command buffers at low clocks. The runner sends 76 empty kernels per token with 8 GB, and 122 with 4 GB.
- The expert waits grow from 72 ms to 75 to 76 ms per token, because the GPU reaches each wait sooner. The SSD reads set the speed even more than before.
- Every run generated the same tokens, and `DeepseekV4Gpu.EncodeAheadGivesTheSameBits` compares the logits and the streams of both paths.
- The empty kernels keep the GPU in a higher power state during the expert waits, more than half of each token. The run draws more power, but each token ends sooner.
- The measurements come from the M5 Pro with macOS 27.2.1. The M1 Pro was not measured. The 90 ms launches of the second queue without a gate show that the result depends on the GPU's scheduler. `--gpu-may-sleep` gives the comparison on another Mac.
- When the gpt-oss GPU runner streams, it also waits for expert reads. The same empty kernels can help it. Not measured yet.
