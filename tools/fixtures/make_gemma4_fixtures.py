"""Writes the Gemma 4 26B-A4B reference values for tests/model/gemma4_*_test.cpp.

The values come from Gemma4ForCausalLM of Hugging Face transformers v5.24.1, run on the
CPU in float32 (ADR-083). The script writes a small checkpoint in tests/fixtures/gemma4/
with the tensor names and BF16 format of google/gemma-4-26B-A4B-it, then loads those
same weights into transformers to record every layer and output tensor.

Run from the repository root:

    uv run --group fixtures tools/fixtures/make_gemma4_fixtures.py

Output files in tests/fixtures/gemma4/:

    small_config.json        6-layer model config in google/gemma-4-26B-A4B-it format
    small_model.safetensors  BF16 weights with model.language_model.* names (tied head)
    small_run.safetensors    12-token prompt followed by 5 decode steps, with per-layer
                             attention, dense MLP, router, MoE, layer outputs, and logits
"""

import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "gemma4"
REAL_MODEL = ROOT / "models" / "gemma-4-26b-a4b-it"
REAL_OUT = ROOT / "tests" / "data" / "gemma4"
REAL_LAYERS = (0, 5, 17, 29)
REAL_TOKENS = 1060
# 16 positions spanning the start, around the 1,024 sliding-window edge, and the 4 decode steps.
REAL_POSITIONS = [0, 1, 7, 63, 255, 511, 1022, 1023, 1024, 1025, 1054, 1055, 1056, 1057, 1058, 1059]

# Small model covering every text feature of google/gemma-4-26B-A4B-it:
# - hidden_size (80) differs from num_heads * head_dim (64) and global (128), and has a
#   non-integer square root so embed_scale and router scalar_root_size are tested.
# - Layers 0, 1, 3, 4 are sliding_attention (head_dim 16, 2 KV heads, window 6, default
#   RoPE theta 10000).
# - Layers 2 and 5 are full_attention (global_head_dim 32, 1 KV head, attention_k_eq_v
#   true, proportional RoPE partial_rotary_factor 0.25 theta 1000000).
# - Every layer has both dense MLP and 8-expert top-2 MoE, gelu_pytorch_tanh, and a
#   non-unit layer_scalar.
SMALL_TEXT = {
    "model_type": "gemma4_text",
    "hidden_size": 80,
    "intermediate_size": 96,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "global_head_dim": 32,
    "num_global_key_value_heads": 1,
    "attention_k_eq_v": True,
    "attention_bias": False,
    "sliding_window": 6,
    "layer_types": [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ],
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "proportional",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    },
    "hidden_activation": "gelu_pytorch_tanh",
    "rms_norm_eps": 1e-6,
    "vocab_size": 160,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": True,
    "final_logit_softcapping": 30.0,
    "hidden_size_per_layer_input": 0,
    "num_kv_shared_layers": 0,
    "enable_moe_block": True,
    "num_experts": 8,
    "top_k_experts": 2,
    "moe_intermediate_size": 32,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
}

PROMPT = 12
STEPS = 5


def release_config() -> dict:
    """config.json in google/gemma-4-26B-A4B-it format, with text_config nested."""
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": SMALL_TEXT,
    }


def normal(gen, *shape, std=1.0, mean=0.0):
    return torch.randn(*shape, generator=gen) * std + mean


def bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).contiguous()


def build_checkpoint(gen) -> dict[str, torch.Tensor]:
    """Random BF16 tensors with google/gemma-4-26B-A4B-it names (tied lm_head omitted)."""
    h = SMALL_TEXT["hidden_size"]
    inter = SMALL_TEXT["intermediate_size"]
    moe_inter = SMALL_TEXT["moe_intermediate_size"]
    experts = SMALL_TEXT["num_experts"]
    heads = SMALL_TEXT["num_attention_heads"]
    vocab = SMALL_TEXT["vocab_size"]
    prefix = "model.language_model."
    tensors: dict[str, torch.Tensor] = {}

    def put(name: str, t: torch.Tensor):
        tensors[prefix + name] = bf16(t)

    def linear(name: str, rows: int, cols: int, gain: float = 1.0):
        put(name, normal(gen, rows, cols, std=gain / (cols**0.5)))

    def norm(name: str, size: int):
        put(name, normal(gen, size, std=0.15, mean=1.0))

    put("embed_tokens.weight", normal(gen, vocab, h, std=0.25))
    norm("norm.weight", h)

    for i, layer_type in enumerate(SMALL_TEXT["layer_types"]):
        p = f"layers.{i}."
        is_full = layer_type == "full_attention"
        d = SMALL_TEXT["global_head_dim"] if is_full else SMALL_TEXT["head_dim"]
        kv_heads = (
            SMALL_TEXT["num_global_key_value_heads"]
            if is_full
            else SMALL_TEXT["num_key_value_heads"]
        )
        linear(p + "self_attn.q_proj.weight", heads * d, h)
        linear(p + "self_attn.k_proj.weight", kv_heads * d, h)
        if not (SMALL_TEXT["attention_k_eq_v"] and is_full):
            linear(p + "self_attn.v_proj.weight", kv_heads * d, h)
        linear(p + "self_attn.o_proj.weight", h, heads * d)
        norm(p + "self_attn.q_norm.weight", d)
        norm(p + "self_attn.k_norm.weight", d)

        norm(p + "input_layernorm.weight", h)
        norm(p + "post_attention_layernorm.weight", h)
        norm(p + "pre_feedforward_layernorm.weight", h)
        norm(p + "post_feedforward_layernorm.weight", h)
        norm(p + "post_feedforward_layernorm_1.weight", h)
        norm(p + "pre_feedforward_layernorm_2.weight", h)
        norm(p + "post_feedforward_layernorm_2.weight", h)

        linear(p + "mlp.gate_proj.weight", inter, h)
        linear(p + "mlp.up_proj.weight", inter, h)
        linear(p + "mlp.down_proj.weight", h, inter)

        linear(p + "router.proj.weight", experts, h, gain=1.5)
        norm(p + "router.scale", h)
        put(p + "router.per_expert_scale", normal(gen, experts, std=0.2, mean=1.0))

        put(p + "experts.gate_up_proj", normal(gen, experts, 2 * moe_inter, h, std=1.0 / (h**0.5)))
        put(
            p + "experts.down_proj",
            normal(gen, experts, h, moe_inter, std=1.0 / (moe_inter**0.5)),
        )
        # Distinct non-unit layer scalars (like the 0.03 to 1.0 range in Gemma 4).
        put(p + "layer_scalar", torch.tensor([0.35 + 0.11 * i]))

    return tensors


def load_reference_model(ckpt: dict[str, torch.Tensor]) -> Gemma4ForCausalLM:
    """Loads the BF16 checkpoint into Gemma4ForCausalLM in float32."""
    cfg = Gemma4TextConfig(**SMALL_TEXT)
    cfg._attn_implementation = "eager"
    model = Gemma4ForCausalLM(cfg).eval()
    prefix = "model.language_model."
    state = {}
    for k, v in ckpt.items():
        assert k.startswith(prefix)
        state["model." + k[len(prefix) :]] = v.float()
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    return model


def record_run(model: Gemma4ForCausalLM, tokens: list[int]) -> dict[str, torch.Tensor]:
    """Runs a 12-token prompt and 5 decode steps, capturing every intermediate tensor."""
    out: dict[str, torch.Tensor] = {"tokens": torch.tensor(tokens, dtype=torch.int32)}
    cache = DynamicCache(config=model.config)
    num_layers = model.config.num_hidden_layers

    step_data: dict[str, torch.Tensor] = {}
    handles = []

    def hook_embed(_m, _inp, result):
        step_data["embed"] = result[0].detach().float().contiguous()

    handles.append(model.model.embed_tokens.register_forward_hook(hook_embed))
    for i in range(num_layers):
        layer = model.model.layers[i]

        def make_layer_pre(idx):
            def fn(_m, args):
                step_data[f"l{idx}.in"] = args[0][0].detach().float().contiguous()

            return fn

        def make_layer_post(idx):
            def fn(_m, _inp, result):
                step_data[f"l{idx}.out"] = result[0].detach().float().contiguous()

            return fn

        def make_attn_post(idx):
            def fn(_m, _inp, result):
                step_data[f"l{idx}.attn_out"] = result[0][0].detach().float().contiguous()

            return fn

        def make_mlp_post(idx):
            def fn(_m, _inp, result):
                step_data[f"l{idx}.mlp_out"] = result[0].detach().float().contiguous()

            return fn

        def make_router_post(idx):
            def fn(_m, _inp, result):
                _probs, weights, indices = result
                step_data[f"l{idx}.router_weights"] = weights.detach().float().contiguous()
                step_data[f"l{idx}.router_idx"] = indices.detach().to(torch.int32).contiguous()

            return fn

        def make_experts_post(idx):
            def fn(_m, _inp, result):
                step_data[f"l{idx}.moe_out"] = result.detach().float().contiguous()

            return fn

        handles.append(layer.register_forward_pre_hook(make_layer_pre(i)))
        handles.append(layer.register_forward_hook(make_layer_post(i)))
        handles.append(layer.self_attn.register_forward_hook(make_attn_post(i)))
        handles.append(layer.mlp.register_forward_hook(make_mlp_post(i)))
        handles.append(layer.router.register_forward_hook(make_router_post(i)))
        handles.append(layer.experts.register_forward_hook(make_experts_post(i)))

    def hook_final_norm(_m, _inp, result):
        step_data["final"] = result[0].detach().float().contiguous()

    handles.append(model.model.norm.register_forward_hook(hook_final_norm))

    with torch.no_grad():
        first = 0
        for step in range(STEPS + 1):
            step_data.clear()
            count = PROMPT if step == 0 else 1
            ids = torch.tensor([tokens[first : first + count]], dtype=torch.long)
            res = model(input_ids=ids, cache=cache, use_cache=True)
            step_data["logits"] = res.logits[0].detach().float().contiguous()
            for k, v in step_data.items():
                out[f"s{step}.{k}"] = v.clone()
            first += count

    for h in handles:
        h.remove()
    return out


def load_real_tensor(index: dict[str, str], name: str) -> torch.Tensor:
    shard = REAL_MODEL / index[name]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(name).float()


def generate_real_layers() -> None:
    """Runs layers 0, 5, 17, 29 of models/gemma-4-26b-a4b-it on 1,060 tokens of docs/design.md."""
    raw_cfg = json.loads((REAL_MODEL / "config.json").read_text())
    cfg = Gemma4TextConfig(**raw_cfg["text_config"])
    cfg._attn_implementation = "eager"

    index = json.loads((REAL_MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    tok = Tokenizer.from_file(str(REAL_MODEL / "tokenizer.json"))
    design_text = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    token_ids = tok.encode(design_text, add_special_tokens=False).ids[:REAL_TOKENS]
    assert len(token_ids) == REAL_TOKENS

    embed_w = load_real_tensor(index, "model.language_model.embed_tokens.weight")
    scale = float(cfg.hidden_size) ** 0.5
    ids_t = torch.tensor(token_ids, dtype=torch.long)
    hidden_in = (embed_w[ids_t] * scale).unsqueeze(0).contiguous()  # [1, T, H]
    del embed_w

    pos_ids = torch.arange(REAL_TOKENS, dtype=torch.long).unsqueeze(0)
    rotary = Gemma4TextRotaryEmbedding(cfg)
    pos_embs = {
        lt: rotary(hidden_in, pos_ids, lt) for lt in ("sliding_attention", "full_attention")
    }
    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": hidden_in,
        "attention_mask": None,
        "cache": None,
        "position_ids": pos_ids,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
    }

    pos_t = torch.tensor(REAL_POSITIONS, dtype=torch.long)
    out: dict[str, torch.Tensor] = {
        "tokens": torch.tensor(token_ids, dtype=torch.int32),
        "positions": torch.tensor(REAL_POSITIONS, dtype=torch.int32),
    }

    for layer_idx in REAL_LAYERS:
        print(f"running real layer {layer_idx} ({cfg.layer_types[layer_idx]})...", flush=True)
        layer = Gemma4TextDecoderLayer(cfg, layer_idx).eval()
        prefix = f"model.language_model.layers.{layer_idx}."
        state = {}
        for name in layer.state_dict().keys():
            state[name] = load_real_tensor(index, prefix + name)
        layer.load_state_dict(state, strict=True)
        del state

        captured: dict[str, torch.Tensor] = {}

        def on_attn(_m, _i, r):
            captured["attn_out"] = r[0][0, pos_t].detach().float().clone()

        def on_mlp(_m, _i, r):
            captured["mlp_out"] = r[0, pos_t].detach().float().clone()

        def on_router(_m, _i, r):
            captured["router_weights"] = r[1][pos_t].detach().float().clone()
            captured["router_idx"] = r[2][pos_t].detach().to(torch.int32).clone()

        def on_exp(_m, _i, r):
            captured["moe_out"] = r[pos_t].detach().float().clone()

        h_attn = layer.self_attn.register_forward_hook(on_attn)
        h_mlp = layer.mlp.register_forward_hook(on_mlp)
        h_router = layer.router.register_forward_hook(on_router)
        h_exp = layer.experts.register_forward_hook(on_exp)

        lt = cfg.layer_types[layer_idx]
        with torch.no_grad():
            layer_out = layer(
                hidden_in,
                shared_kv_states={},
                position_embeddings=pos_embs[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
            )
        for h in (h_attn, h_mlp, h_router, h_exp):
            h.remove()

        out[f"l{layer_idx}.attn_out"] = captured["attn_out"]
        out[f"l{layer_idx}.mlp_out"] = captured["mlp_out"]
        out[f"l{layer_idx}.router_idx"] = captured["router_idx"]
        out[f"l{layer_idx}.router_weights"] = captured["router_weights"]
        out[f"l{layer_idx}.moe_out"] = captured["moe_out"]
        out[f"l{layer_idx}.out"] = layer_out[0, pos_t].detach().float().clone()
        del layer

    REAL_OUT.mkdir(parents=True, exist_ok=True)
    save_file(out, str(REAL_OUT / "layers.safetensors"))
    print(f"wrote {len(out)} tensors to {REAL_OUT / 'layers.safetensors'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="run real checkpoint layers 0, 5, 17, 29")
    args = parser.parse_args()
    if args.real:
        generate_real_layers()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(42)
    ckpt = build_checkpoint(gen)
    tokens = torch.randint(0, SMALL_TEXT["vocab_size"], (PROMPT + STEPS,), generator=gen).tolist()

    (OUT / "small_config.json").write_text(json.dumps(release_config(), indent=2) + "\n")
    save_file(ckpt, str(OUT / "small_model.safetensors"))

    model = load_reference_model(ckpt)
    run = record_run(model, tokens)
    save_file(run, str(OUT / "small_run.safetensors"))
    print(f"Wrote {len(ckpt)} model tensors and {len(run)} run tensors to {OUT}")


if __name__ == "__main__":
    main()
