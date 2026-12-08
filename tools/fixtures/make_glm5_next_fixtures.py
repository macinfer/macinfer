"""Writes the GLM-5.3-Flash reference values for the tests in tests/model/glm5_next_*_test.cpp.

The values come from the glm5_next code of Hugging Face transformers 5.26.0, run on the
CPU in float32. The script writes a small checkpoint with the tensor names and formats of
zai-org/GLM-5.3-Flash, and transformers reads that checkpoint through its own loader and
conversion rules. So the C++ loader and transformers read the same file.

Run the script from the repository root with the fixtures-qwen4 group (which pins
transformers 5.26.0, accelerate, and torch):

    uv run --group fixtures-qwen4 tools/fixtures/make_glm5_next_fixtures.py

The output files in tests/fixtures/glm5_next/ are small, and the repository keeps them:

    small_config.json        the configuration of a 6-layer model in the release layout
    small_model.safetensors  random weights with the release tensor names and dtypes:
                             FP8 E4M3 with float32 block scales for dense MLPs, shared and
                             routed experts, and DSA q_a/q_b/kv_a/o projections; BF16 and
                             float32 for every other tensor
    small_run.safetensors    one run of that model: a 23-token prompt, then 5 decode steps.
                             It records the inputs and outputs of every layer and its parts,
                             and the logits of each step
"""

import json
import pathlib
import tempfile

import torch
from safetensors.torch import load_file, save_file
from transformers import Glm5NextConfig, Glm5NextForConditionalGeneration, Glm5NextTextConfig
from transformers.models.glm5_next import modeling_glm5_next

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "glm5_next"
PREFIX = "model.language_model."

# Small 6-layer model covering all three real layer kinds:
#   layers 0, 1: KDA + dense MLP
#   layer 2, 4:  KDA + MoE
#   layer 3, 5:  DSA + MoE
# swiglu_limit is 0.5 so clamping triggers on dense, shared, and routed MLPs in small_run.
SMALL = {
    "hidden_size": 64,
    "num_hidden_layers": 6,
    "first_k_dense_replace": 2,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "vocab_size": 160,
    "max_position_embeddings": 4096,
    "pad_token_id": 150,
    "eos_token_id": [150, 151, 152],
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "swiglu_limit": 0.5,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "mhc": True,
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 20,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "deepseek_sparse_attention",
        "linear_attention",
        "deepseek_sparse_attention",
    ],
    "mlp_layer_types": ["dense", "dense", "sparse", "sparse", "sparse", "sparse"],
    "indexer_types": ["full"] * 6,
    "linear_attn_config": {
        "num_heads": 4,
        "head_dim": 16,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "kda_layers": [0, 1, 2, 4],
        "full_attn_layers": [3, 5],
    },
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "q_lora_rank": 32,
    "kv_lora_rank": 24,
    "qk_nope_head_dim": 16,
    "qk_rope_head_dim": 0,
    "qk_head_dim": 16,
    "v_head_dim": 16,
    "mla_use_nope": True,
    "index_n_heads": 2,
    "index_head_dim": 16,
    "index_kpool": 4,
    "index_kpool_compress": True,
    "index_kpool_always_select_tail": True,
    "index_topk": 8,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "moe_router_dtype": "float32",
    "num_nextn_predict_layers": 0,
    "use_cache": True,
}

# Tiny vision config used only when constructing Glm5NextForConditionalGeneration for loading.
SMALL_VISION = {
    "depth": 1,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "out_hidden_size": 64,
    "projection_intermediate_size": 64,
    "image_size": 28,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "attention_bias": True,
    "attention_dropout": 0.0,
}

# 23 tokens = 5 complete groups of 4 plus a 3-token tail; 5 decode steps cross two boundaries.
PROMPT = [
    3, 17, 42, 9, 120, 77, 5, 64, 33, 101, 12, 150, 8, 19, 140, 2, 56, 91, 23, 7, 130, 45, 66
]
DECODE_STEPS = 5
FP8_MAX = 448.0

FP8_SUFFIXES = (
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
    ".mlp.shared_experts.gate_proj.weight",
    ".mlp.shared_experts.up_proj.weight",
    ".mlp.shared_experts.down_proj.weight",
    ".self_attn.q_a_proj.weight",
    ".self_attn.q_b_proj.weight",
    ".self_attn.kv_a_proj_with_mqa.weight",
    ".self_attn.o_proj.weight",
)

F32_SUFFIXES = (
    "hc_attn_base",
    "hc_attn_scale",
    "hc_ffn_base",
    "hc_ffn_scale",
    ".self_attn.A_log",
    ".self_attn.dt_bias",
    ".mlp.gate.e_score_correction_bias",
)


def random_weights(model, generator):
    """Fills every text parameter with deterministic random values at realistic scales."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not (name.startswith("model.language_model.") or name == "lm_head.weight"):
                continue
            if name.endswith("A_log"):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.5)
            elif name.endswith("dt_bias"):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.5)
            elif name.endswith(".base"):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.3)
            elif name.endswith(".scale"):
                param.copy_(0.5 + torch.rand(param.shape, generator=generator) * 0.5)
            elif name.endswith("index_kpool_compress_ape"):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.3)
            elif name.endswith("k_norm.bias"):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.1)
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                param.copy_(1.0 + torch.randn(param.shape, generator=generator) * 0.15)
            elif "conv1d" in name:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.4)
            elif "embed_tokens" in name:
                param.copy_(torch.randn(param.shape, generator=generator))
            else:
                fan_in = param.shape[-1]
                param.copy_(torch.randn(param.shape, generator=generator) / fan_in**0.5)
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buf.copy_(torch.randn(buf.shape, generator=generator) * 0.2)


def bf16(tensor):
    return tensor.detach().to(torch.bfloat16).contiguous()


def fp8_blocks(weight):
    """FP8 E4M3 codes and float32 scales per 128 x 128 block, matching the release."""
    rows, cols = weight.shape
    block = 128
    grid_rows, grid_cols = -(-rows // block), -(-cols // block)
    scales = torch.empty(grid_rows, grid_cols, dtype=torch.float32)
    codes = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
    for r in range(grid_rows):
        for c in range(grid_cols):
            part = weight[r * block : (r + 1) * block, c * block : (c + 1) * block].float()
            scale = part.abs().max().clamp_min(1e-12) / FP8_MAX
            scales[r, c] = scale
            codes[r * block : (r + 1) * block, c * block : (c + 1) * block] = (
                part / scale
            ).to(torch.float8_e4m3fn)
    return codes, scales


def is_kda_layer(release_name):
    if ".layers." not in release_name:
        return False
    layer = int(release_name.split(".layers.")[1].split(".")[0])
    return SMALL["layer_types"][layer] == "linear_attention"


def release_tensors(model, text_config):
    """Exports text weights with the exact tensor names and dtypes of zai-org/GLM-5.3-Flash."""
    out = {}
    not_converted = []
    for name, tensor in model.state_dict().items():
        if name.startswith("model.visual."):
            continue
        if name == "lm_head.weight":
            out[name] = bf16(tensor)
            not_converted.append("lm_head")
            continue
        assert name.startswith(PREFIX), name
        release = name

        # Reverse transformers conversion mappings back to release checkpoint names.
        release = release.replace(".self_attn.forget_gate.", ".self_attn.")
        release = release.replace(".attn_hc.fn", ".hc_attn_fn")
        release = release.replace(".attn_hc.base", ".hc_attn_base")
        release = release.replace(".attn_hc.scale", ".hc_attn_scale")
        release = release.replace(".ffn_hc.fn", ".hc_ffn_fn")
        release = release.replace(".ffn_hc.base", ".hc_ffn_base")
        release = release.replace(".ffn_hc.scale", ".hc_ffn_scale")

        if release.endswith(".mlp.experts.gate_up_proj"):
            base = release[: -len("gate_up_proj")]
            inter = text_config.moe_intermediate_size
            for e in range(tensor.shape[0]):
                for part, w in (("gate_proj", tensor[e, :inter]), ("up_proj", tensor[e, inter:])):
                    codes, scales = fp8_blocks(w)
                    out[f"{base}{e}.{part}.weight"] = codes
                    out[f"{base}{e}.{part}.weight_scale_inv"] = scales
            continue

        if release.endswith(".mlp.experts.down_proj"):
            base = release[: -len("down_proj")]
            for e in range(tensor.shape[0]):
                codes, scales = fp8_blocks(tensor[e])
                out[f"{base}{e}.down_proj.weight"] = codes
                out[f"{base}{e}.down_proj.weight_scale_inv"] = scales
            continue

        if release.endswith(".self_attn.conv1d.weight"):
            base = release[: -len("conv1d.weight")]
            chunks = tensor.chunk(3, dim=0)
            for tag, part in zip(("q_conv1d", "k_conv1d", "v_conv1d"), chunks):
                out[f"{base}{tag}.weight"] = bf16(part)
                not_converted.append(f"{base}{tag}")
            continue

        # KDA layers keep all self_attn projections in BF16 (including o_proj).
        want_fp8 = any(release.endswith(suf) for suf in FP8_SUFFIXES) and not (
            release.endswith(".self_attn.o_proj.weight") and is_kda_layer(release)
        )
        if want_fp8:
            base = release[: -len(".weight")]
            codes, scales = fp8_blocks(tensor)
            out[release] = codes
            out[f"{base}.weight_scale_inv"] = scales
            continue

        if any(release.endswith(suf) for suf in F32_SUFFIXES):
            out[release] = tensor.detach().float().contiguous()
        else:
            out[release] = bf16(tensor)

        if release.endswith(".weight"):
            not_converted.append(release[: -len(".weight")])
        else:
            not_converted.append(release)

    # Also strip PREFIX -> model. for modules_to_not_convert compatibility with release config.
    nc_full = sorted(
        set(not_converted)
        | {n.replace(PREFIX, "model.") for n in not_converted if n.startswith(PREFIX)}
    )
    return out, nc_full


def release_config(not_converted):
    return {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "tie_word_embeddings": False,
        "text_config": {**SMALL, "model_type": "glm5_next_text"},
        "vision_config": {**SMALL_VISION, "model_type": "glm5_next_vision"},
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": not_converted,
        },
    }


def transformers_text_config_dict(small_dict):
    """Maps release layer_types name 'deepseek_sparse_attention' to transformers' 'indexed_attention'."""
    out = dict(small_dict)
    out["layer_types"] = [
        "indexed_attention" if t == "deepseek_sparse_attention" else t
        for t in small_dict["layer_types"]
    ]
    return out


class Recorder:
    """Records inputs and outputs of every layer and its parts for each step."""

    def __init__(self, model):
        self.values = {}
        self.step = 0
        self.handles = []
        text = model.model.language_model
        for i, layer in enumerate(text.layers):
            self.hook(layer, f"layer{i}", inputs=True)
            self.hook(layer.attn_hc, f"layer{i}.attn_hc")
            self.hook(layer.self_attn, f"layer{i}.attn")
            if layer.block_type != "linear_attention":
                self.hook(layer.self_attn.indexer, f"layer{i}.indexer")
            self.hook(layer.ffn_hc, f"layer{i}.ffn_hc")
            if hasattr(layer.mlp, "gate"):
                self.hook(layer.mlp.gate, f"layer{i}.router")
            self.hook(layer.mlp, f"layer{i}.mlp")
        self.hook(text.hc_head, "hc_head")
        self.hook(text.norm, "final_norm")

    def hook(self, module, name, inputs=False):
        def record(_module, args, output):
            prefix = f"s{self.step}.{name}"
            if inputs:
                self.values[f"{prefix}.in"] = args[0]
            outputs = output if isinstance(output, tuple) else (output,)
            for j, value in enumerate(outputs):
                if isinstance(value, torch.Tensor):
                    self.values[f"{prefix}.out{j}"] = value

        self.handles.append(module.register_forward_hook(record))

    def tensors(self):
        out = {}
        for name, value in self.values.items():
            value = value.detach()
            if value.dim() > 1 and value.shape[0] == 1:
                value = value[0]
            if value.dtype in (torch.int64, torch.int32):
                out[name] = value.to(torch.int32).contiguous().clone()
            else:
                out[name] = value.float().contiguous().clone()
        return out


def deterministic_topk():
    """Forces stable tie-breaking in the DSA indexer so C++ and PyTorch match on equal scores."""
    select = modeling_glm5_next.select_topk_indices

    def stable(scores, budget, deterministic=False):
        return select(scores, budget, deterministic=True)

    modeling_glm5_next.select_topk_indices = stable


def run(model):
    recorder = Recorder(model)
    tokens = list(PROMPT)
    logits = []
    with torch.no_grad():
        output = model(input_ids=torch.tensor([PROMPT]), use_cache=True)
        cache = output.cache
        logits.append(output.logits[0])
        for step in range(1, DECODE_STEPS + 1):
            recorder.step = step
            token = int(output.logits[0, -1].argmax())
            tokens.append(token)
            output = model(
                input_ids=torch.tensor([[token]]),
                cache=cache,
                use_cache=True,
            )
            cache = output.cache
            logits.append(output.logits[0])
    values = recorder.tensors()
    values["tokens"] = torch.tensor(tokens, dtype=torch.int32)
    for step, step_logits in enumerate(logits):
        values[f"s{step}.logits"] = step_logits.float().contiguous()
    return values


def check_loaded(model, tensors, text_config):
    """Confirms transformers decoded the release checkpoint exactly as the C++ loader will."""
    state = model.state_dict()
    assert torch.equal(
        state["model.language_model.embed_tokens.weight"],
        tensors[PREFIX + "embed_tokens.weight"].float(),
    )
    assert torch.equal(state["lm_head.weight"], tensors["lm_head.weight"].float())

    def decoded(base):
        return tensors[base + ".weight"].float() * tensors[base + ".weight_scale_inv"][0, 0]

    # Dense MLP in layer 0 (FP8).
    assert torch.equal(
        state["model.language_model.layers.0.mlp.gate_proj.weight"],
        decoded(PREFIX + "layers.0.mlp.gate_proj"),
    )
    # KDA conv1d concatenated from q/k/v_conv1d in layer 0 (BF16).
    expected_conv = torch.cat(
        [
            tensors[PREFIX + f"layers.0.self_attn.{t}_conv1d.weight"].float()
            for t in ("q", "k", "v")
        ],
        dim=0,
    )
    assert torch.equal(state["model.language_model.layers.0.self_attn.conv1d.weight"], expected_conv)
    assert state["model.language_model.layers.0.self_attn.conv1d.weight"].dtype == torch.float32
    # DSA FP8 and BF16 mix in layer 3.
    assert torch.equal(
        state["model.language_model.layers.3.self_attn.q_a_proj.weight"],
        decoded(PREFIX + "layers.3.self_attn.q_a_proj"),
    )
    assert torch.equal(
        state["model.language_model.layers.3.self_attn.kv_b_proj.weight"],
        tensors[PREFIX + "layers.3.self_attn.kv_b_proj.weight"].float(),
    )
    # MoE experts in layer 3 (FP8).
    inter = text_config.moe_intermediate_size
    for e in (0, text_config.n_routed_experts - 1):
        base = f"{PREFIX}layers.3.mlp.experts.{e}."
        gate_up = state["model.language_model.layers.3.mlp.experts.gate_up_proj"][e]
        assert torch.equal(gate_up[:inter], decoded(base + "gate_proj"))
        assert torch.equal(gate_up[inter:], decoded(base + "up_proj"))
        assert torch.equal(
            state["model.language_model.layers.3.mlp.experts.down_proj"][e],
            decoded(base + "down_proj"),
        )
    print("loaded", len(state), "tensors; all release format checks passed")


def make_small():
    generator = torch.Generator().manual_seed(7)
    tf_text = Glm5NextTextConfig(**transformers_text_config_dict(SMALL))
    full_cfg = Glm5NextConfig(text_config=tf_text.to_dict(), vision_config=SMALL_VISION)
    model = Glm5NextForConditionalGeneration(full_cfg).float()
    random_weights(model, generator)
    tensors, not_converted = release_tensors(model, tf_text)

    OUT.mkdir(parents=True, exist_ok=True)
    rel_cfg = release_config(not_converted)
    (OUT / "small_config.json").write_text(json.dumps(rel_cfg, indent=2) + "\n")
    save_file(tensors, str(OUT / "small_model.safetensors"))

    # Reload through transformers' own FP8 and weight-conversion loader.
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        load_cfg = dict(rel_cfg)
        load_cfg["text_config"] = {
            **transformers_text_config_dict(SMALL),
            "model_type": "glm5_next_text",
        }
        (folder / "config.json").write_text(json.dumps(load_cfg))
        # Include dummy vision weights from the freshly created model so strict loading passes.
        with_vision = dict(load_file(str(OUT / "small_model.safetensors")))
        for k, v in model.state_dict().items():
            if k.startswith("model.visual."):
                with_vision[k] = v.detach().float().contiguous()
        save_file(with_vision, str(folder / "model.safetensors"))
        loaded = Glm5NextForConditionalGeneration.from_pretrained(folder, dtype=torch.float32)

    # transformers' Concatenate conversion keeps BF16 on the fused KDA conv1d weight even when
    # from_pretrained receives dtype=torch.float32; cast the loaded model to float32 before running.
    loaded = loaded.float().eval()
    loaded.config.text_config._attn_implementation = "eager"
    check_loaded(loaded, tensors, tf_text)
    save_file(run(loaded), str(OUT / "small_run.safetensors"))


def main():
    torch.set_num_threads(4)
    deterministic_topk()
    make_small()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
