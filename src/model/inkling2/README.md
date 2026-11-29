# Inkling-2-Mini

This folder holds the port of Inkling-2-Mini from Thinking Machines (milestone 10 in the design doc, ADR-037). Milestone 10 builds a CPU reference first, as milestone 8 did for DeepSeek-V4 (ADR-066).

Thinking Machines publishes no inference code. The reference is the `inkling2_loop` port of Hugging Face transformers v5.24.1. Each part has a test against fixtures from that port. `tools/fixtures/make_inkling2_fixtures.py` makes the fixtures.

There is one header and one source file for each part:

- `config`: the model configuration from the release's `config.json`
- `linear`: the BF16, NVFP4 and MXFP8 linear layers
- `ops`: the norms, the length limits, the short convolutions, the block residuals and the message gates of the loop
- `attention`: the attention of both kinds, window and global, with the relative-position bias, the sink and the output gate
- `moe`: the routing and the experts
- `layer`: one decoder layer, inside or outside the loop
- `weights`: reads the weights of a layer and the weights outside the layers from the checkpoint, copied or mapped. It also has the repack's spec, and reads the experts from a repack (ADR-068).
- `model`: the whole model: the embedding, the layers with the loop passes, and the output head

The engine runs the text model only. The vision tower and the drafter in `mtp.safetensors` stay in the checkpoint (ADR-066, ADR-041).
