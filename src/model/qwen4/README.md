# Qwen 4

This folder holds the port of Qwen 4 from the Qwen Team (milestone 11 in the design doc). The first target is Qwen4-35B-A3B in its official FP8 release (`Qwen/Qwen4-35B-A3B-FP8`). Like milestones 8 and 10, milestone 11 builds a CPU reference first.

The reference is the `qwen4_moe` model code of Hugging Face transformers 5.26.0. Each part has a test against fixtures from that code. `tools/fixtures/make_qwen4_fixtures.py` makes the fixtures.

The parts of a layer share one header, `layer.hpp`, and each has its own source file:

- `config`: the model configuration from the release's `config.json`
- `linear`: the BF16 and FP8 linear layers
- `ops`: the norms, RoPE, the causal convolutions and the bfloat16 rounding
- `residual`: the gated residual that mixes the streams before each block and adds its output back
- `deltanet`: the Gated DeltaNet layers, token by token
- `attention`: the Qwen Sparse Attention layers with their indexer
- `moe`: the router, the routed experts and the shared expert
- `ple`: the n-gram hashes, the n-gram table and the n-gram layer
- `layer`: one decoder layer
- `weights`: reads the weights from the checkpoint or from a repack, and has the repack's spec. The repack writes the n-gram table into its own file, `ngram.safetensors`.
- `model`: the whole model: the embedding, the layers, the last mix and the output head
- `gpu_runner`: decode on the GPU with the kernels of `src/kernels/qwen4_*.h`, from a repack: the dense weights in GPU memory, the experts streamed through the shared expert store, and the n-gram rows read from `ngram.safetensors`

The engine runs the text model only. The vision tower (`model.visual.*`) and the multi-token prediction layer (`mtp.*`) stay in the checkpoint.

The Qwen 4 code does not change the code of the other model families. It copies what it needs from them, and it has its own kernels.
