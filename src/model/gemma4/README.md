# Gemma 4

This folder holds the CPU reference port of `google/gemma-4-26B-A4B-it` (ADR-099). The reference is `Gemma4ForCausalLM` of Hugging Face `transformers` v5.24.1 (`models/gemma4/modeling_gemma4.py`), and `tools/fixtures/make_gemma4_fixtures.py` generates the synthetic fixtures.

There is one header and one source file for each part:

- `config`: the model configuration from `config.json` (nested `text_config` or standalone `gemma4_text`)
- `linear`: BF16 matrix-matrix multiplication through Accelerate `cblas_sgemm`
- `ops`: `Gemma4RMSNorm`, weightless RMSNorm, `gelu_pytorch_tanh`, logit softcapping, and standard or proportional split-half RoPE
- `attention`: sliding-window and global GQA attention with QK-Norm, weightless V-Norm, score scale 1.0, and `attention_k_eq_v`
- `moe`: the dense GeGLU MLP, the router, and the routed GeGLU experts
- `layer`: one decoder layer with parallel dense MLP and MoE branches and `layer_scalar`
- `weights`: loads BF16 weights from a checkpoint (copied or mapped via `FileMaps`) with tied embeddings
- `model`: the whole text model: scaled embedding, layers, final norm, tied head, and final logit softcap

The engine runs the text model only. The vision tower stays out of the loaded weights.
