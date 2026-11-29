# ADR-020: The simple GPU runner of milestone 3

Date: 2026-11-21
Status: Accepted

## Context

Milestone 3 asks for gpt-oss-20b on the GPU with simple kernels, and its exit is the teacher-forced gate and the greedy gate. The kernels of every step of the decode plan exist (ADR-019). The CPU runner already walks the same plan with the same weight store, expert store and KV cache, and it matches transformers (ADR-014).

The plan splits one token into 25 segments. Each segment ends at a hand-off to the CPU: after a router, the CPU must map the chosen experts to slots before the expert kernels can run. After the last segment, the CPU reads the logits.

## Decision

1. Each segment becomes one command buffer. The CPU encodes it, submits it, and waits for the commit feedback, which also reports a GPU error. The hand-off then reads the router's expert ids from shared memory and gets their slots from the expert store. It writes the slots' GPU addresses into two product tables, one for gate_up and one for down (ADR-019, item 5). The next segment's expert kernels read those tables.
2. A pass holds one token. A prompt goes in token by token.
3. The runner does not prefetch, so its plan has no RouterGuess steps and the store keeps no prefetch reserve.
4. Inside a command buffer, the runner puts a barrier before a dispatch in two cases. In the first, the dispatch reads a buffer that an earlier dispatch wrote. In the second, it writes a buffer that an earlier dispatch read or wrote. In all other cases there is no barrier, so q, k and v run without barriers between them.
5. Only one command buffer is in flight, so one parameter arena serves all of them. It resets after each segment.
6. `load_model()` opens the memory for both runners: the config, the fixed weights, the expert store, the float32 KV cache, the RoPE tables and the plan.
7. `macinfer generate` uses the GPU runner unless `--cpu` is given. The GPU runner writes no profile rows and no routing trace yet. With `--profile` or `--trace` it stops and points to `--cpu`.

## Alternatives Considered

- Encode the next segment while the GPU runs the current one. It needs one parameter arena per command buffer in flight, and the experts of a segment are known only after the hand-off before it. That belongs to the fast runner.
- One command buffer per token, with the expert choice read on the GPU. The expert store runs on the CPU, because it reads missing experts from the SSD (design doc: Expert streaming).
- A barrier before every dispatch. It is simpler, but it removes the overlap of independent steps, and the hazard check costs a few set lookups per step.
- Prefill in passes of several tokens, as the CPU runner does (ADR-016). The GPU form of that uses TensorOps `matmul2d`, the work of milestone 7.

## Consequences

Measured on 2026-11-21 on the M5 Pro, with gpt-oss-20b and Xcode 27.3 beta 2:

| Check | Result |
| --- | --- |
| Teacher forced, 160 tokens, 2 GB expert cache, against transformers | Worst cosine 0.999999999903, the same top token at every step |
| Greedy, `p32.txt`, 256 tokens, `--date 2026-11-16` | The same answer as the CPU runner on the M1 Pro, byte for byte |
| Decode, `p32.txt`, all experts in RAM | 41.7 tokens/s, 54% of the measured limit of 77.6 |
| Prefill, `p32.txt`, one token per pass | 30.9 tokens/s |

- The design doc's greedy gate asks for 64 tokens on 10 prompts against golden tokens. The check above covers one prompt, with the CPU runner as the reference. More prompts need more golden answers.
- The GPU idles while the CPU hands off and encodes. The fast runner of milestone 4 can encode ahead and use faster matrix-vector kernels.
- The profile rows and the routing trace of the GPU runner are open. The command queue already logs the GPU time of each segment.
- On the synthetic model, a cache of 4 slots gives the same logits bit for bit as all experts in RAM: the streaming invariant holds on the GPU too.
