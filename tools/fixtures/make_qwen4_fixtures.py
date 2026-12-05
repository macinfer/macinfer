"""Writes the Qwen 4 reference values for the tests in tests/model/qwen4_*_test.cpp.

The values come from the qwen4_moe code of Hugging Face transformers 5.26.0, run on the
CPU in float32. The script uses transformers' own loader too: it writes a small checkpoint
with the names and formats of the FP8 release, and transformers reads it with its
conversion rules. So the C++ loader and transformers read the same file. On a Mac,
transformers decodes the FP8 tensors at load time: code times scale in float32.

The fixtures-qwen4 dependency group pins transformers. It conflicts with the Inkling pin,
so it has its own group. Read the installed models/qwen4_moe/modeling_qwen4_moe.py before
you change the pin. Run the script from the repository root:

    uv run --group fixtures-qwen4 tools/fixtures/make_qwen4_fixtures.py

The output files in tests/fixtures/qwen4/ are small, and the repository keeps them:

    small_config.json        the configuration of an 8-layer model, in the release's format
    small_model.safetensors  that model's random weights, with the release's names and
                             formats: FP8 experts with float32 block scales, an FP8 n-gram
                             table in shards with one bfloat16 scale, BF16 everything else
    small_run.safetensors    one run of that model: a 24-token prompt, then 5 decode steps.
                             It keeps the inputs and outputs of every layer and of its parts,
                             and the logits of each step

The small model has the parts of Qwen4-35B-A3B at a smaller size: three DeltaNet layers
and one sparse attention layer, twice, and the n-gram layer at layer 1. Its indexer keeps
2 groups of 4 tokens, fewer than the prompt has, so the selection matters. The prompt has
an end-of-text token in the middle, where the n-gram hashes start again.
"""

import argparse
import json
import pathlib
import tempfile

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "qwen4"
PREFIX = "model.language_model."

EOS = 150
# The small model. The keys are the release's names in text_config (config.json).
SMALL = {
    "hidden_size": 64,
    "num_hidden_layers": 8,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3
    + ["full_attention"],
    "vocab_size": 160,
    "max_position_embeddings": 4096,
    "bos_token_id": EOS,
    "eos_token_id": EOS,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [2, 1, 1],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "mamba_ssm_dtype": "float32",
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "norm_topk_prob": True,
    "hc_count": 4,
    "hc_lowrank": 8,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 1000,
    "make_ngram_vocab_size_divisible_by": 16,
    "split_ngram_parts": 4,
    "seed": 1234,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "output_gate_type": "sigmoid",
    "attention_bias": False,
    "tie_word_embeddings": False,
    "full_attention_interval": 4,
}

# A prompt of 24 tokens with an end-of-text token at position 11.
PROMPT = [3, 17, 42, 9, 120, 77, 5, 64, 33, 101, 12, EOS, 8, 19, 140, 2, 56, 91, 23, 7, 130, 45,
          66, 14]
DECODE_STEPS = 5
FP8_MAX = 448.0


def random_weights(model, generator):
    """Random values for every parameter, at sizes that keep the activations near 1."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("A_log"):
                param.copy_(torch.log(torch.empty(param.shape).uniform_(1, 16, generator=generator)))
            elif name.endswith("dt_bias"):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.5)
            elif param.dim() == 1:
                # The norms multiply by (1 + weight), the gated norm by its weight.
                scale = 0.2
                base = 1.0 if name.endswith("linear_attn.norm.weight") else 0.0
                param.copy_(base + torch.randn(param.shape, generator=generator) * scale)
            elif "conv1d" in name:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.4)
            elif "ngram_embedding" in name or "embed_tokens" in name:
                param.copy_(torch.randn(param.shape, generator=generator))
            else:
                fan_in = param.shape[-1]
                param.copy_(torch.randn(param.shape, generator=generator) / fan_in**0.5)


def bf16(tensor):
    return tensor.detach().to(torch.bfloat16).contiguous()


def fp8_blocks(weight):
    """FP8 E4M3 codes and float32 scales per 128 x 128 block, as the release stores them."""
    rows, cols = weight.shape
    block = 128
    grid_rows, grid_cols = -(-rows // block), -(-cols // block)
    scales = torch.empty(grid_rows, grid_cols, dtype=torch.float32)
    codes = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
    for r in range(grid_rows):
        for c in range(grid_cols):
            part = weight[r * block:(r + 1) * block, c * block:(c + 1) * block].float()
            scale = part.abs().max().clamp_min(1e-12) / FP8_MAX
            scales[r, c] = scale
            codes[r * block:(r + 1) * block, c * block:(c + 1) * block] = (part / scale).to(
                torch.float8_e4m3fn)
    return codes, scales


def release_tensors(model, config):
    """The model's weights with the names and formats of the FP8 release."""
    out = {}
    not_converted = []
    for name, tensor in model.state_dict().items():
        if name.startswith("lm_head."):
            out[name] = bf16(tensor)
            not_converted.append("lm_head")
            continue
        assert name.startswith("model."), name
        release = PREFIX + name[len("model."):]
        if ".mlp.experts.gate_up_proj" in release:
            base = release.replace("gate_up_proj", "")
            inter = config.moe_intermediate_size
            for e in range(tensor.shape[0]):
                for part, weight in (("gate_proj", tensor[e, :inter]), ("up_proj", tensor[e, inter:])):
                    codes, scales = fp8_blocks(weight)
                    out[f"{base}{e}.{part}.weight"] = codes
                    out[f"{base}{e}.{part}.weight_scale_inv"] = scales
        elif ".mlp.experts.down_proj" in release:
            base = release.replace("down_proj", "")
            for e in range(tensor.shape[0]):
                codes, scales = fp8_blocks(tensor[e])
                out[f"{base}{e}.down_proj.weight"] = codes
                out[f"{base}{e}.down_proj.weight_scale_inv"] = scales
        elif release.endswith("ngram_embedding.weight"):
            # The release stores this one scale as bfloat16 [1], unlike the experts' float32
            # block scales. The codes come from the rounded scale, as the loader reads it.
            scale = (tensor.abs().max() / FP8_MAX).to(torch.bfloat16).float()
            codes = (tensor / scale).to(torch.float8_e4m3fn)
            for i, shard in enumerate(codes.chunk(config.split_ngram_parts, dim=0)):
                out[release.replace(".weight", f".shard_{i}.weight")] = shard.contiguous()
            out[release.replace(".weight", ".weight_scale")] = scale.reshape(1).to(torch.bfloat16)
        elif tensor.dtype == torch.int64:
            out[release] = tensor.contiguous()
        else:
            out[release] = bf16(tensor)
            if release.endswith(".weight") and tensor.dim() == 2 and "embed" not in release:
                not_converted.append(release[: -len(".weight")])
            if release.endswith("conv1d.weight"):
                not_converted.append(release[: -len(".weight")])
    not_converted.append(PREFIX + "embed_tokens")
    return out, sorted(set(not_converted))


def release_config(not_converted):
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "language_model_only": True,
        "tie_word_embeddings": False,
        "text_config": {**SMALL, "model_type": "qwen4_moe_text"},
        "quantization_config": {
            "quant_method": "fp8",
            "weight_per_tensor": False,
            "act_per_tensor": False,
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": not_converted,
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        },
    }


class Recorder:
    """Keeps the inputs and outputs of the parts of every layer, per step."""

    def __init__(self, model):
        self.values = {}
        self.step = 0
        self.handles = []
        text = model.model
        for i, layer in enumerate(text.layers):
            self.hook(layer, f"layer{i}", inputs=True)
            if layer.ple is not None:
                self.hook(layer.ple, f"layer{i}.ple")
                self.hook(layer.ple.ple_embedding, f"layer{i}.ngram")
            self.hook(layer.attn_hyper_connection, f"layer{i}.attn_hc")
            if layer.layer_type == "linear_attention":
                self.hook(layer.linear_attn, f"layer{i}.attn")
            else:
                self.hook(layer.self_attn, f"layer{i}.attn")
                self.hook(layer.self_attn.indexer, f"layer{i}.indexer")
            self.hook(layer.mlp_hyper_connection, f"layer{i}.mlp_hc")
            self.hook(layer.mlp.gate, f"layer{i}.router")
            self.hook(layer.mlp, f"layer{i}.mlp")
        self.hook(text.hyper_connection_mixer, "final_mix")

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
            # Clones: some outputs are the same tensor as the next input.
            if value.dtype in (torch.int64, torch.int32):
                out[name] = value.to(torch.int32).contiguous().clone()
            else:
                out[name] = value.float().contiguous().clone()
        return out


def deterministic_topk():
    """The indexer picks groups with torch.topk, which returns equal scores in an order that
    PyTorch does not define. After the ReLU, several groups often score exactly 0. The
    reference has a deterministic mode, a stable sort that keeps the lower group first, and
    the C++ port does the same. The fixtures use that mode, so that they do not depend on
    torch.topk's order."""
    select = modeling_qwen4_moe.select_topk_indices

    def stable(scores, budget, deterministic=False):
        return select(scores, budget, deterministic=True)

    modeling_qwen4_moe.select_topk_indices = stable


def run(model):
    recorder = Recorder(model)
    tokens = list(PROMPT)
    logits = []
    with torch.no_grad():
        output = model(input_ids=torch.tensor([PROMPT]), use_cache=True)
        cache = output.past_key_values
        logits.append(output.logits[0])
        for step in range(1, DECODE_STEPS + 1):
            recorder.step = step
            token = int(output.logits[0, -1].argmax())
            tokens.append(token)
            output = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                           use_cache=True)
            cache = output.past_key_values
            logits.append(output.logits[0])
    values = recorder.tensors()
    values["tokens"] = torch.tensor(tokens, dtype=torch.int32)
    for step, step_logits in enumerate(logits):
        values[f"s{step}.logits"] = step_logits.float().contiguous()
    return values


def make_small():
    generator = torch.Generator().manual_seed(4)
    config = Qwen4MoeTextConfig(**SMALL)
    model = Qwen4MoeForCausalLM(config).float()
    random_weights(model, generator)
    tensors, not_converted = release_tensors(model, config)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "small_config.json").write_text(json.dumps(release_config(not_converted), indent=2) + "\n")
    save_file(tensors, str(OUT / "small_model.safetensors"))

    # transformers reads the written checkpoint with its own loader, as it reads the release.
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        # The text model reads a text config. The release keeps the quantization_config at
        # the top level, next to text_config, so it moves along.
        release = release_config(not_converted)
        text = {**release["text_config"], "architectures": ["Qwen4MoeForCausalLM"],
                "quantization_config": release["quantization_config"]}
        (folder / "config.json").write_text(json.dumps(text))
        save_file(load_file(str(OUT / "small_model.safetensors")), str(folder / "model.safetensors"))
        loaded = Qwen4MoeForCausalLM.from_pretrained(folder, dtype=torch.float32)
    loaded.eval()
    check_loaded(loaded, tensors, config)
    save_file(run(loaded), str(OUT / "small_run.safetensors"))


def check_loaded(model, tensors, config):
    """Makes sure that the loader read the weights of the file as the C++ loader reads them:
    the embedding, each expert matrix decoded as code * scale with the gate rows before the
    up rows, and n-gram rows from each shard times the table's scale."""
    state = model.state_dict()
    embed = state["model.embed_tokens.weight"]
    assert torch.equal(embed, tensors[PREFIX + "embed_tokens.weight"].float())

    def decoded(name):
        codes = tensors[name + ".weight"].float()
        return codes * tensors[name + ".weight_scale_inv"][0, 0]

    inter = config.moe_intermediate_size
    for layer in (0, config.num_hidden_layers - 1):
        experts = f"model.layers.{layer}.mlp.experts."
        for e in (0, config.num_experts - 1):
            base = f"{PREFIX}layers.{layer}.mlp.experts.{e}."
            gate_up = state[experts + "gate_up_proj"][e]
            assert torch.equal(gate_up[:inter], decoded(base + "gate_proj"))
            assert torch.equal(gate_up[inter:], decoded(base + "up_proj"))
            assert torch.equal(state[experts + "down_proj"][e], decoded(base + "down_proj"))

    # transformers keeps the n-gram table as FP8 codes and multiplies at lookup time.
    ple = model.model.layers[SMALL["ple_layer_ids"][0] - 1].ple.ple_embedding.ngram_embedding
    table = PREFIX + f"layers.{SMALL['ple_layer_ids'][0] - 1}.ple.ple_embedding.ngram_embedding."
    scale = tensors[table + "weight_scale"].float()
    shard_rows = tensors[table + "shard_0.weight"].shape[0]
    for row in (0, shard_rows - 1, shard_rows, ple.num_embeddings - 1):
        shard = tensors[table + f"shard_{row // shard_rows}.weight"]
        expected = shard[row % shard_rows].float() * scale
        assert torch.equal(ple(torch.tensor([row]))[0].float(), expected), row
    print("loaded", len(state), "tensors; the checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    torch.set_num_threads(4)
    deterministic_topk()
    make_small()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
