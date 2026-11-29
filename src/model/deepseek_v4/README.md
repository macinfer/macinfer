# DeepSeek-V4-Flash

This folder holds the port of DeepSeek-V4-Flash from its `0731` checkpoint (milestones 8 and 9 in the design doc, ADR-037). Milestone 8 builds a CPU reference first (ADR-042).

There is one header and one source file for each V4 primitive:

- `config`: the model configuration from `config.json`
- `quant`: the FP8 and FP4 round trips and the Hadamard transform
- `rope`: the two RoPE tables
- `norm`: the RMS norm
- `hyper_connections`: the hyper-connections with the Sinkhorn mix
- `linear`: the FP8 and FP4 linear layers
- `compressor`: the token compressor of the CSA and HCA layers
- `indexer`: the Lightning Indexer of the CSA layers
- `attention`: the attention of all three kinds, with the sink and the grouped output
- `moe`: the routing (by token ID in the first 3 layers, by score in the others) and the experts
- `layer`: one decoder layer, with its two hyper-connection mixes
- `weights`: reads the weights of a layer, of the head and of the DSpark stages from the checkpoint, copied or mapped
- `model`: the whole model: the embedding, all layers and the output head
- `dspark`: the DSpark drafter of the `mtp.*` tensors, which guesses a block of 5 tokens (ADR-063). The engine does not decode with it, and `bench_v4_dspark` measures its drafts
- `gpu_runner`: the whole model on the GPU, one token per pass, with the experts streamed from the repack (milestone 9). At load it warms up, and with too little RAM it gives cache blocks back to macOS (ADR-056)
- `runner`: the model step that `macinfer generate` and `macinfer chat` use, around the GPU runner (ADR-055)

Each primitive gets a test against fixtures from DeepSeek's reference code (`inference/model.py`). `tools/fixtures/make_deepseek_v4_fixtures.py` makes the fixtures (ADR-043).
