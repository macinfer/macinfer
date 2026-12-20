"""Generate small reference fixtures for Mistral 5 (NemoChonk).

Run from the repository root:

    uv run tools/fixtures/make_mistral5_fixtures.py

Writes tests/fixtures/mistral5/:
  - small_params.json        8-sublayer (5-block) params.json in Mistral 5 format
  - small_model.safetensors  BF16 fixed weights + packed MXFP4 routed experts + dummy
                             vision/MTP/qscale tensors for repack leave_out tests
  - small_run.safetensors    reference traces and logits for a 10-token prompt and 4 decode steps

The reference math follows mistral/Mistral5-NemoChonk-Preview (Apache-2.0):
  - 3-stream wide residual connections (wide_residual.py)
  - Gated DeltaProduct linear attention with 3 Householder updates and gate-first group RMSNorm
    (gdp.py)
  - NoPE Sparse MQA with DSA lightning indexer (sparse_mqa.py, indexer.py)
  - Clamped squared-ReLU dense FFN and latent shortcut MoE (mlp.py, moe.py)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "mistral5"

FP4_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def small_params() -> dict:
    # 8 sublayers -> 5 blocks:
    #   block 0: M(0) + -(1)   GDP + dense FFN
    #   block 1: M(2)          standalone GDP (no FFN)
    #   block 2: *(3) + E(4)   Sparse MQA + DSA indexer + latent shortcut MoE
    #   block 3: M(5) + E(6)   GDP + latent shortcut MoE
    #   block 4: M(7)          standalone GDP (no FFN)
    pattern = "M-M*EMEM"
    sharing = ",".join("full" if ch == "*" else "off" for ch in pattern)
    return {
        "dim": 64,
        "n_layers": len(pattern),
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 128,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "nope": "nope",
        "dsa": {
            "topk": 6,
            "n_heads": 2,
            "head_dim": 16,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {
                "activation": "softplus",
                "lower_bound": None,
            },
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {
                    "init": 0.999,
                    "max_forget": 0.1,
                },
            },
        },
        "converted": {
            "PackMxfp4RoutedExperts": True,
        },
    }


def make_bf16(gen: torch.Generator, shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)


def make_mxfp4(gen: torch.Generator, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    assert cols % 32 == 0
    # Generate random E2M1 nibbles (0..15) and modest E8M0 scales around 2^-5 .. 2^-3.
    lo = torch.randint(0, 16, (rows, cols // 2), generator=gen, dtype=torch.uint8)
    hi = torch.randint(0, 16, (rows, cols // 2), generator=gen, dtype=torch.uint8)
    codes = lo | (hi << 4)
    scales = torch.randint(121, 125, (rows, cols // 32), generator=gen, dtype=torch.uint8)
    return codes, scales


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, packed = codes.shape
    cols = packed * 2
    lo = FP4_E2M1[(codes & 0x0F).long()]
    hi = FP4_E2M1[((codes >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(rows, cols)
    # E8M0 exponent -> 2^(e - 127).
    scale_f32 = (scales.to(torch.int32) << 23).view(torch.float32)
    return (vals.view(rows, cols // 32, 32) * scale_f32.unsqueeze(-1)).reshape(rows, cols)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * w.float()


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    return (xf - mean) * torch.rsqrt(var + eps) * w.float() + b.float()


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    return torch.relu(c).square()


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    # streams: [T, S, H]
    factors = torch.sigmoid(read_logit.float())
    return torch.einsum("s,tsh->th", factors, streams.float())


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    write_scale = (2.0 * torch.sigmoid(write_logit.float())).view(1, -1, 1)
    retention = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, -1, 1)
    return streams.float() * retention + update.float().unsqueeze(1) * write_scale


def build_weights(cfg: dict) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(20261218)
    dim = cfg["dim"]
    vocab = cfg["vocab_size"]
    inter = cfg["hidden_dim"]
    streams = cfg["residual"]["wide_residual"]["num_residuals"]
    gdp = cfg["gdp"]
    dsa = cfg["dsa"]
    moe = cfg["moe"]
    pattern = cfg["hybrid_layer_pattern"]

    weights: dict[str, torch.Tensor] = {}
    weights["tok_embeddings.weight"] = make_bf16(gen, (vocab, dim), 0.15)
    weights["wide_residual_readout.read_logit"] = make_bf16(gen, (streams,), 0.4)
    weights["norm.weight"] = (1.0 + 0.05 * torch.randn((dim,), generator=gen)).to(torch.bfloat16)
    weights["output.weight"] = make_bf16(gen, (vocab, dim), 0.12)

    q_dim = gdp["n_qk_heads"] * gdp["qk_head_dim"]
    k_dim = gdp["n_qk_heads"] * gdp["num_householder"] * gdp["qk_head_dim"]
    v_dim = gdp["n_v_heads"] * gdp["num_householder"] * gdp["v_head_dim"]
    out_dim = gdp["n_v_heads"] * gdp["v_head_dim"]
    conv_k = gdp["conv_kernel_size"]

    for i, sym in enumerate(pattern):
        p = f"layers.{i}."
        if sym in ("M", "*"):
            weights[p + "attention_connection.reader.read_logit"] = make_bf16(gen, (streams,), 0.3)
            weights[p + "attention_connection.writer.write_logit"] = make_bf16(gen, (streams,), 0.3)
            weights[p + "attention_connection.writer.discount.retention_logit"] = (
                2.0 + 0.3 * torch.randn((streams,), generator=gen)
            ).to(torch.bfloat16)
            weights[p + "attention_norm.weight"] = (
                1.0 + 0.05 * torch.randn((dim,), generator=gen)
            ).to(torch.bfloat16)

        if sym == "M":
            weights[p + "attention.wq.weight"] = make_bf16(gen, (q_dim, dim))
            weights[p + "attention.wk.weight"] = make_bf16(gen, (k_dim, dim))
            weights[p + "attention.wv.weight"] = make_bf16(gen, (v_dim, dim))
            weights[p + "attention.wo_gate.weight"] = make_bf16(gen, (out_dim, dim))
            weights[p + "attention.w_decay.weight"] = make_bf16(gen, (gdp["n_v_heads"], dim))
            weights[p + "attention.w_beta.weight"] = make_bf16(
                gen, (gdp["n_v_heads"] * gdp["num_householder"], dim)
            )
            weights[p + "attention.wo.weight"] = make_bf16(gen, (dim, out_dim))
            weights[p + "attention.q_conv1d.weight"] = make_bf16(gen, (q_dim, conv_k), 0.25)
            weights[p + "attention.k_conv1d.weight"] = make_bf16(gen, (k_dim, conv_k), 0.25)
            weights[p + "attention.v_conv1d.weight"] = make_bf16(gen, (v_dim, conv_k), 0.25)
            weights[p + "attention.decay.A_log"] = (
                -1.0 + 0.3 * torch.randn((gdp["n_v_heads"],), generator=gen)
            ).to(torch.bfloat16)
            weights[p + "attention.decay.dt_bias"] = make_bf16(gen, (gdp["n_v_heads"],), 0.3)
            weights[p + "attention.o_norm.weight"] = (
                1.0 + 0.05 * torch.randn((out_dim,), generator=gen)
            ).to(torch.bfloat16)
        elif sym == "*":
            attn_q = cfg["n_heads"] * cfg["head_dim"]
            hd = cfg["head_dim"]
            weights[p + "attention.wq.weight"] = make_bf16(gen, (attn_q, dim))
            weights[p + "attention.wk.weight"] = make_bf16(gen, (hd, dim))
            weights[p + "attention.wv.weight"] = make_bf16(gen, (hd, dim))
            weights[p + "attention.wo.weight"] = make_bf16(gen, (dim, attn_q))
            idx_h = dsa["n_heads"]
            idx_d = dsa["head_dim"]
            weights[p + "attention.indexer.q_input_norm.weight"] = (
                1.0 + 0.05 * torch.randn((dim,), generator=gen)
            ).to(torch.bfloat16)
            weights[p + "attention.indexer.q_input_norm.bias"] = make_bf16(gen, (dim,), 0.05)
            weights[p + "attention.indexer.wq_b.weight"] = make_bf16(gen, (idx_h * idx_d, dim))
            weights[p + "attention.indexer.wk.weight"] = make_bf16(gen, (idx_d, dim))
            weights[p + "attention.indexer.k_norm.weight"] = (
                1.0 + 0.05 * torch.randn((idx_d,), generator=gen)
            ).to(torch.bfloat16)
            weights[p + "attention.indexer.k_norm.bias"] = make_bf16(gen, (idx_d,), 0.05)
            weights[p + "attention.indexer.weights_proj.weight"] = make_bf16(gen, (idx_h, dim))
        elif sym in ("-", "E"):
            # Shortcut MoE (shortcut_moe_pos1) fuses the MoE sublayer into the preceding
            # mixer's checkpoint namespace (layers.<i - 1>.*), matching real Nano/Flash shards.
            fp = f"layers.{i - 1}." if sym == "E" else p
            weights[fp + "ffn_connection.reader.read_logit"] = make_bf16(gen, (streams,), 0.3)
            weights[fp + "ffn_connection.writer.write_logit"] = make_bf16(gen, (streams,), 0.3)
            weights[fp + "ffn_connection.writer.discount.retention_logit"] = (
                2.0 + 0.3 * torch.randn((streams,), generator=gen)
            ).to(torch.bfloat16)
            weights[fp + "ffn_norm.weight"] = (
                1.0 + 0.05 * torch.randn((dim,), generator=gen)
            ).to(torch.bfloat16)

            if sym == "-":
                weights[fp + "ffn.ffn.w1.weight"] = make_bf16(gen, (inter, dim))
                weights[fp + "ffn.ffn.w2.weight"] = make_bf16(gen, (dim, inter))
            else:
                latent = moe["expert_latent_dim"]
                exp_inter = moe["expert_hidden_dim"]
                shared_inter = exp_inter * moe["num_shared_experts"]
                num_exp = moe["num_experts"]
                weights[fp + "shortcut_moe_reader.read_logit"] = make_bf16(gen, (streams,), 0.3)
                weights[fp + "shortcut_moe_pre_norm.weight"] = (
                    1.0 + 0.05 * torch.randn((dim,), generator=gen)
                ).to(torch.bfloat16)
                weights[fp + "gate.weight"] = make_bf16(gen, (num_exp, dim), 0.2)
                weights[fp + "router_biases"] = torch.randn(
                    (num_exp,), generator=gen, dtype=torch.float32
                ) * 0.1
                weights[fp + "routed_expert_down_proj.weight"] = make_bf16(gen, (latent, dim))
                weights[fp + "routed_expert_norm.weight"] = (
                    1.0 + 0.05 * torch.randn((latent,), generator=gen)
                ).to(torch.bfloat16)
                weights[fp + "routed_expert_up_proj.weight"] = make_bf16(gen, (dim, latent))
                weights[fp + "shared_experts.w1.weight"] = make_bf16(gen, (shared_inter, dim))
                weights[fp + "shared_experts.w2.weight"] = make_bf16(gen, (dim, shared_inter))
                for e in range(num_exp):
                    w1_c, w1_s = make_mxfp4(gen, exp_inter, latent)
                    w2_c, w2_s = make_mxfp4(gen, latent, exp_inter)
                    weights[fp + f"experts.{e}.w1.weight"] = w1_c
                    weights[fp + f"experts.{e}.w1.weight_scale"] = w1_s
                    weights[fp + f"experts.{e}.w2.weight"] = w2_c
                    weights[fp + f"experts.{e}.w2.weight_scale"] = w2_s

    # Dummy tensors that repack must leave out (vision, MTP, and NVIDIA MXFP8 hint scales).
    weights["vision_encoder.ln_pre.weight"] = torch.ones((8,), dtype=torch.bfloat16)
    weights["mtp_norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
    weights["layers.0.attention.wq.qscale_weight"] = torch.ones((q_dim, dim // 32), dtype=torch.float32)
    return weights


def run_reference(cfg: dict, weights: dict[str, torch.Tensor], token_ids: list[int], state: dict):
    dim = cfg["dim"]
    streams_n = cfg["residual"]["wide_residual"]["num_residuals"]
    max_forget = cfg["residual"]["wide_residual"]["retention"]["max_forget"]
    eps = cfg["norm_eps"]
    clamp_scale = cfg["squared_relu_tanh_clamp_scale"]
    gdp_cfg = cfg["gdp"]
    dsa_cfg = cfg["dsa"]
    moe_cfg = cfg["moe"]
    pattern = cfg["hybrid_layer_pattern"]

    # Build blocks list.
    blocks = []
    for i, sym in enumerate(pattern):
        if sym in ("M", "*"):
            blocks.append({"mixer_sub": i, "mixer": sym, "ffn_sub": -1, "ffn": None})
        else:
            blocks[-1]["ffn_sub"] = blocks[-1]["mixer_sub"] if sym == "E" else i
            blocks[-1]["ffn"] = sym

    ids = torch.tensor(token_ids, dtype=torch.long)
    emb = weights["tok_embeddings.weight"].float()[ids]  # [T, H]
    streams = emb.unsqueeze(1).repeat(1, streams_n, 1)  # [T, S, H]

    traces = {}
    for b, blk in enumerate(blocks):
        mp = f"layers.{blk['mixer_sub']}."
        mixer_in = rms_norm(
            wide_read(streams, weights[mp + "attention_connection.reader.read_logit"]),
            weights[mp + "attention_norm.weight"],
            eps,
        )

        shortcut_in = None
        if blk["ffn"] == "E":
            fp = f"layers.{blk['ffn_sub']}."
            shortcut_in = rms_norm(
                wide_read(streams, weights[fp + "shortcut_moe_reader.read_logit"]),
                weights[fp + "shortcut_moe_pre_norm.weight"],
                eps,
            )

        if blk["mixer"] == "M":
            heads = gdp_cfg["n_v_heads"]
            kd = gdp_cfg["qk_head_dim"]
            vd = gdp_cfg["v_head_dim"]
            hh = gdp_cfg["num_householder"]
            conv_k = gdp_cfg["conv_kernel_size"]

            q_raw = mixer_in @ weights[mp + "attention.wq.weight"].float().T
            k_raw = mixer_in @ weights[mp + "attention.wk.weight"].float().T
            v_raw = mixer_in @ weights[mp + "attention.wv.weight"].float().T
            gate = mixer_in @ weights[mp + "attention.wo_gate.weight"].float().T
            decay_raw = mixer_in @ weights[mp + "attention.w_decay.weight"].float().T
            beta_raw = mixer_in @ weights[mp + "attention.w_beta.weight"].float().T

            mixed = torch.cat([q_raw, k_raw, v_raw], dim=-1)  # [T, C]
            conv_w = torch.cat(
                [
                    weights[mp + "attention.q_conv1d.weight"].float(),
                    weights[mp + "attention.k_conv1d.weight"].float(),
                    weights[mp + "attention.v_conv1d.weight"].float(),
                ],
                dim=0,
            )  # [C, conv_k]
            st = state.setdefault(
                b,
                {
                    "conv": torch.zeros((conv_k - 1, mixed.shape[1]), dtype=torch.float32),
                    "ssm": torch.zeros((heads, vd, kd), dtype=torch.float32),
                },
            )
            conv_outs = []
            for t in range(mixed.shape[0]):
                win = torch.cat([st["conv"], mixed[t : t + 1]], dim=0)  # [conv_k, C]
                acc = (win.T * conv_w).sum(dim=-1)
                conv_outs.append(F.silu(acc))
                st["conv"] = win[1:].clone()
            conv_out = torch.stack(conv_outs, dim=0)

            qw, kw, vw = q_raw.shape[1], k_raw.shape[1], v_raw.shape[1]
            q_all = conv_out[:, :qw].view(-1, heads, kd)
            k_all = conv_out[:, qw : qw + kw].view(-1, heads, hh, kd)
            v_all = conv_out[:, qw + kw :].view(-1, heads, hh, vd)

            q_all = q_all * torch.rsqrt((q_all * q_all).sum(dim=-1, keepdim=True) + 1e-6)
            k_all = k_all * torch.rsqrt((k_all * k_all).sum(dim=-1, keepdim=True) + 1e-6)
            q_all = q_all * (kd**-0.5)

            a_log = weights[mp + "attention.decay.A_log"].float()
            dt_bias = weights[mp + "attention.decay.dt_bias"].float()
            lb = gdp_cfg["decay"]["lower_bound"]

            core_outs = []
            for t in range(mixed.shape[0]):
                g = -torch.exp(a_log) * F.softplus(decay_raw[t] + dt_bias)
                if lb is not None:
                    g = torch.clamp(g, min=lb)
                decay = torch.exp(g).view(heads, 1, 1)
                st["ssm"] = st["ssm"] * decay
                beta_t = torch.sigmoid(beta_raw[t].view(heads, hh))
                for p_idx in range(hh):
                    kp = k_all[t, :, p_idx, :]  # [H, kd]
                    vp = v_all[t, :, p_idx, :]  # [H, vd]
                    v_hat = torch.einsum("hvk,hk->hv", st["ssm"], kp)
                    delta = (vp - v_hat) * beta_t[:, p_idx : p_idx + 1]
                    st["ssm"] = st["ssm"] + torch.einsum("hv,hk->hvk", delta, kp)
                out_t = torch.einsum("hvk,hk->hv", st["ssm"], q_all[t])
                core_outs.append(out_t.reshape(-1))
            core = torch.stack(core_outs, dim=0)  # [T, heads*vd]
            # Mamba2 gated group RMSNorm: gate before norm.
            gated = (core * F.silu(gate)).view(-1, heads, vd)
            var = (gated * gated).mean(dim=-1, keepdim=True)
            normed = (gated * torch.rsqrt(var + eps)).reshape(-1, heads * vd) * weights[
                mp + "attention.o_norm.weight"
            ].float()
            mixer_out = normed @ weights[mp + "attention.wo.weight"].float().T
        else:
            n_heads = cfg["n_heads"]
            hd = cfg["head_dim"]
            idx_h = dsa_cfg["n_heads"]
            idx_d = dsa_cfg["head_dim"]
            idx_eps = dsa_cfg["norm_eps"]
            topk = dsa_cfg["topk"]

            q_all = (mixer_in @ weights[mp + "attention.wq.weight"].float().T).view(-1, n_heads, hd)
            k_all = mixer_in @ weights[mp + "attention.wk.weight"].float().T
            v_all = mixer_in @ weights[mp + "attention.wv.weight"].float().T

            q_in = layer_norm(
                mixer_in,
                weights[mp + "attention.indexer.q_input_norm.weight"],
                weights[mp + "attention.indexer.q_input_norm.bias"],
                idx_eps,
            )
            idx_q = (q_in @ weights[mp + "attention.indexer.wq_b.weight"].float().T).view(
                -1, idx_h, idx_d
            )
            idx_k = layer_norm(
                mixer_in @ weights[mp + "attention.indexer.wk.weight"].float().T,
                weights[mp + "attention.indexer.k_norm.weight"],
                weights[mp + "attention.indexer.k_norm.bias"],
                idx_eps,
            )
            idx_w = mixer_in @ weights[mp + "attention.indexer.weights_proj.weight"].float().T
            w_scale = (idx_d**-0.5) * (idx_h**-0.5)

            st = state.setdefault(b, {"k": [], "v": [], "ik": []})
            attn_outs = []
            picks_all = []
            for t in range(mixer_in.shape[0]):
                st["k"].append(k_all[t])
                st["v"].append(v_all[t])
                st["ik"].append(idx_k[t])
                pos = len(st["k"])
                K = torch.stack(st["k"], dim=0)  # [pos, hd]
                V = torch.stack(st["v"], dim=0)  # [pos, hd]
                IK = torch.stack(st["ik"], dim=0)  # [pos, idx_d]

                if pos <= topk:
                    chosen = list(range(pos))
                else:
                    dots = torch.einsum("hd,pd->ph", idx_q[t], IK)
                    scores = (torch.relu(dots) * (idx_w[t] * w_scale)).sum(dim=-1)
                    # Deterministic stable descending sort by score.
                    order = sorted(range(pos), key=lambda j: -float(scores[j]))
                    chosen = order[:topk]
                picks_all.extend(chosen)

                sel = torch.tensor(chosen, dtype=torch.long)
                ks = K[sel]  # [S, hd]
                vs = V[sel]  # [S, hd]
                attn_scores = torch.einsum("hd,sd->hs", q_all[t], ks) * (hd**-0.5)
                probs = torch.softmax(attn_scores, dim=-1)
                out_t = torch.einsum("hs,sd->hd", probs, vs).reshape(-1)
                attn_outs.append(out_t)
            mixer_out = torch.stack(attn_outs, dim=0) @ weights[mp + "attention.wo.weight"].float().T
            traces[f"block_{b}_picks"] = torch.tensor(picks_all, dtype=torch.int32)

        streams = wide_write(
            streams,
            mixer_out,
            weights[mp + "attention_connection.writer.write_logit"],
            weights[mp + "attention_connection.writer.discount.retention_logit"],
            max_forget,
        )

        if blk["ffn"] is not None:
            fp = f"layers.{blk['ffn_sub']}."
            ffn_in = rms_norm(
                wide_read(streams, weights[fp + "ffn_connection.reader.read_logit"]),
                weights[fp + "ffn_norm.weight"],
                eps,
            )
            if blk["ffn"] == "-":
                mid = clamped_relu2(ffn_in @ weights[fp + "ffn.ffn.w1.weight"].float().T, clamp_scale)
                ffn_out = mid @ weights[fp + "ffn.ffn.w2.weight"].float().T
            else:
                assert shortcut_in is not None
                router_logits = shortcut_in @ weights[fp + "gate.weight"].float().T
                scores = torch.sigmoid(router_logits)
                bias = weights[fp + "router_biases"].float()
                keys = (
                    router_logits + bias
                    if moe_cfg["router_bias_space"] == "logit"
                    else scores + bias
                )
                topk = moe_cfg["num_experts_per_tok"]
                routed_scale = moe_cfg["routed_scale"]
                latent_in = shortcut_in @ weights[fp + "routed_expert_down_proj.weight"].float().T
                routed_latent = torch.zeros_like(latent_in)
                picked_experts = []
                for t in range(ffn_in.shape[0]):
                    order = sorted(range(moe_cfg["num_experts"]), key=lambda e: -float(keys[t, e]))[:topk]
                    picked_experts.extend(order)
                    sel_scores = [float(scores[t, e]) for e in order]
                    s_sum = sum(sel_scores)
                    for e, sc in zip(order, sel_scores):
                        w1 = dequant_mxfp4(
                            weights[fp + f"experts.{e}.w1.weight"],
                            weights[fp + f"experts.{e}.w1.weight_scale"],
                        )
                        w2 = dequant_mxfp4(
                            weights[fp + f"experts.{e}.w2.weight"],
                            weights[fp + f"experts.{e}.w2.weight_scale"],
                        )
                        mid = clamped_relu2(latent_in[t] @ w1.T, clamp_scale)
                        routed_latent[t] += (sc / s_sum * routed_scale) * (mid @ w2.T)
                routed_latent = rms_norm(
                    routed_latent, weights[fp + "routed_expert_norm.weight"], eps
                )
                routed_out = routed_latent @ weights[fp + "routed_expert_up_proj.weight"].float().T
                sh_mid = clamped_relu2(
                    ffn_in @ weights[fp + "shared_experts.w1.weight"].float().T, clamp_scale
                )
                shared_out = sh_mid @ weights[fp + "shared_experts.w2.weight"].float().T
                ffn_out = routed_out + shared_out
                traces[f"block_{b}_experts"] = torch.tensor(picked_experts, dtype=torch.int32)

            streams = wide_write(
                streams,
                ffn_out,
                weights[fp + "ffn_connection.writer.write_logit"],
                weights[fp + "ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )

        traces[f"block_{b}_out"] = streams.reshape(streams.shape[0], -1).contiguous()

    readout = wide_read(streams, weights["wide_residual_readout.read_logit"])
    hidden = rms_norm(readout, weights["norm.weight"], eps)
    logits = hidden @ weights["output.weight"].float().T
    return logits, traces


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = small_params()
    weights = build_weights(cfg)

    (OUT / "small_params.json").write_text(json.dumps(cfg, indent=2) + "\n")
    save_file(weights, str(OUT / "small_model.safetensors"))

    prompt_ids = [1, 17, 42, 7, 105, 3, 88, 12, 64, 9]
    state: dict = {}
    prompt_logits, prompt_traces = run_reference(cfg, weights, prompt_ids, state)

    run_tensors: dict[str, torch.Tensor] = {
        "prompt_ids": torch.tensor(prompt_ids, dtype=torch.int32),
        "prompt_logits": prompt_logits.contiguous(),
    }
    for k, v in prompt_traces.items():
        run_tensors["prompt_" + k] = v.contiguous()

    decode_ids = []
    decode_logits_list = []
    next_tok = int(torch.argmax(prompt_logits[-1]).item())
    for step in range(4):
        decode_ids.append(next_tok)
        step_logits, step_traces = run_reference(cfg, weights, [next_tok], state)
        decode_logits_list.append(step_logits[0])
        for k, v in step_traces.items():
            run_tensors[f"decode_{step}_{k}"] = v.contiguous()
        next_tok = int(torch.argmax(step_logits[0]).item())

    run_tensors["decode_ids"] = torch.tensor(decode_ids, dtype=torch.int32)
    run_tensors["decode_logits"] = torch.stack(decode_logits_list, dim=0).contiguous()

    save_file(run_tensors, str(OUT / "small_run.safetensors"))
    print(f"Wrote fixtures to {OUT} (decode_ids={decode_ids})")


if __name__ == "__main__":
    main()
