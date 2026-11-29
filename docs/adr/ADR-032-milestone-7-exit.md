# ADR-032: MXFP4 prompt passes beat the dequantize-to-fp16 baseline, the exit of milestone 7

Date: 2026-11-21
Status: Accepted

## Context

The exit of milestone 7 asks for a prefill on TensorOps with MXFP4 multi-plane tensors. On a 2,048-token prompt, it must be faster than a dequantize-to-fp16 baseline. The GPU runner reads a prompt in passes on TensorOps (ADR-031). Its experts multiply the checkpoint's MXFP4 bytes directly (ADR-028). The design doc does not define the baseline further.

## Decision

1. The baseline is the same prompt pass, with one change in the expert steps. `dequantize_mxfp4` writes each expert's matrix as half weights, and `matmul_f16` multiplies them (ADR-029). Everything else is the same: the grouping, the attention and the BF16 products. `GpuRunnerOptions::prefill_baseline` selects it, for the benchmark only.
2. `bench_prefill` measures the exit. It reads the first 2,048 tokens of `bench/prompts/p8192.txt` as one prompt, in passes of up to 512 tokens. Each mode opens its own runner, and the best of 3 runs after one warm-up counts.
3. The exit holds, so milestone 7 is done.

## Alternatives Considered

- Keep a half copy of every expert in RAM, dequantized once at load. For gpt-oss-20b that needs four times the 10.2 GB of experts, which no 24 GB Mac holds.
- Compare with token-by-token reading. That compares the TensorOps passes with the decode kernels, not MXFP4 with half weights.

## Consequences

`bench_prefill` on the M5 Pro, gpt-oss-20b, Xcode 27.3 beta 2, on battery power, 2,048 tokens:

| Mode | Expert cache | Best time | Tokens/s | GPU busy |
| --- | --- | --- | --- | --- |
| MXFP4 prompt passes | All experts | 2.78 s | 737 | 2.76 s |
| Dequantize-to-fp16 baseline | All experts | 3.65 s | 561 | 3.63 s |
| Token by token | All experts | 34.5 s | 59 | 33.8 s |
| MXFP4 prompt passes | 2 GB | 5.48 s | 374 | 2.76 s |
| Dequantize-to-fp16 baseline | 2 GB | 6.35 s | 323 | 3.62 s |

- MXFP4 is 1.32 times as fast as the baseline with every expert in RAM, and 1.16 times with a 2 GB cache. With 2 GB, both read about the same experts from the SSD for each pass.
- The prompt passes are 12.4 times as fast as reading the prompt token by token.
- A longer prompt reads slower: 942 tokens/s for the 1,091 tokens of `p1024.txt` (ADR-031) and 737 for 2,048 tokens. Each token's attention reads every earlier position, and the attention kernel is still the simple one of the decode path. Faster attention for long prompts is open.
- The runs were on battery power, and nothing ran on an M1-class GPU.
