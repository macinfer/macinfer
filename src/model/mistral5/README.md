# Mistral 5 (`mistral5`)

CPU reference, weight loader, repack layout, and Metal 4 runner for the Mistral 5 NemoChonk family (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Flash-422B-A24B-Preview`).

## Architecture summary

- Three wide residual streams (`num_residuals = 3`, `max_forget = 0.1`) with learned per-sublayer `read_logit`, `write_logit`, and `retention_logit`.
- Hybrid sublayer pattern (`hybrid_layer_pattern`) with four sublayer types:
  - `M`: Gated DeltaProduct (GDP) linear attention with width-4 causal SiLU conv1d, softplus decay (optional lower bound `-20.0` in Flash), 3 Householder delta-rule updates per token, and gate-first group RMSNorm.
  - `*`: NoPE Sparse Multi-Query Attention (`n_kv_heads = 1`, `head_dim = 256`) with a DSA lightning indexer (`index_head_dim = 128`, `topk = 2048`).
  - `-`: Dense clamped squared-ReLU FFN (`relu(16 * tanh(x / 16))^2`).
  - `E`: Latent shortcut MoE (512 MXFP4 routed experts, top-10 normalized sigmoid routing with bias in score space on Nano or logit space on Flash, latent projection + RMSNorm, plus 1 BF16 shared expert). Routed experts read the pre-mixer residual streams while the shared expert reads the post-mixer streams.
- Fixed weights ship in BF16 and routed experts ship in packed OCP MXFP4 (`U8` codes + `U8` E8M0 scales). Repack copies the published bytes unchanged and omits vision, MTP, and optional FP8 hint scale tensors (`*.qscale_weight`).
