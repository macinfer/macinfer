# Qwen 4

This folder holds the port of Qwen 4 from the Qwen Team (milestone 11 in the design doc). The first target is Qwen4-35B-A3B in its official FP8 release (`Qwen/Qwen4-35B-A3B-FP8`). Like milestones 8 and 10, milestone 11 builds a CPU reference first.

The reference is the `qwen4_moe` model code of Hugging Face transformers 5.26.0. Each part has a test against fixtures from that code. `tools/fixtures/make_qwen4_fixtures.py` makes the fixtures.

There is one header and one source file for each part:

- `config`: the model configuration from the release's `config.json`

The engine runs the text model only. The vision tower (`model.visual.*`) and the multi-token prediction layer (`mtp.*`) stay in the checkpoint.

The Qwen 4 code does not change the code of the other model families. It copies what it needs from them, and it has its own kernels.
