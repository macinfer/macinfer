"""Writes the Inkling-2-Mini reference values for the tests in tests/model/inkling2_*_test.cpp.

The values come from the inkling2_loop port of Hugging Face transformers v5.24.1, run on
the CPU in float32 (ADR-066). Thinking Machines publishes no inference code of its own.
The script uses transformers' own loader too: it writes a small checkpoint with the names
and formats of the release, and transformers reads it with its conversion rules. So the
C++ loader and transformers read the same file.

The fixtures dependency group pins transformers. Read the installed
models/inkling2_loop/modeling_inkling2_loop.py before you change the pin. Run the script
from the repository root:

    uv run --group fixtures tools/fixtures/make_inkling2_fixtures.py

The output files in tests/fixtures/inkling2/ are small, and the repository keeps them:

    quant.safetensors        NVFP4 and MXFP8 expert matrices with their decoded values,
                             from transformers' Inkling2LoopDequantizeExperts
    small_config.json        the configuration of an 8-layer model, in the release's format
    small_model.safetensors  that model's random weights, with the release's names and
                             formats. Layers 0 to 5 have NVFP4 experts, layers 6 and 7 MXFP8
    small_run.safetensors    one run of that model: a 20-token prompt, then 5 decode steps.
                             It keeps the inputs and outputs of every layer run and of its
                             parts, and the logits of each step

The small model has the parts of Inkling-2-Mini at a smaller size. Layers 2 to 5 run
three times. Layers 1, 3 and 7 are global, so each layer kind appears inside and outside
the loop. Its window and its relative extent are shorter than the prompt, and its
log-scaling floor is inside the prompt.

With --real, the script runs layers 1, 5, 7, 11, 20 and 23 of the release in
models/inkling-2-mini, one at a time, on inputs made from the embeddings of 1,304 tokens
of docs/design.md. It writes the results at 21 positions to
tests/data/inkling-2-mini/layers.safetensors (Git LFS). A layer's experts take about 4 GB
in float32. Make sure that no other model process runs first:

    uv run --group fixtures tools/fixtures/make_inkling2_fixtures.py --real

With --real --noise, it runs the same layers with their input moved by float32 noise and
prints how far the reference moves from the --real values. With --noise alone, it does the
same for the run of the small model.
"""

import argparse
import json
import pathlib
import tempfile

import torch
from safetensors.torch import save_file
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
from transformers.core_model_loading import Inkling2LoopDequantizeExperts
from transformers.cache_utils import DynamicCache

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "inkling2"

# The small model. The keys are the release's names in text_config (config.json).
SMALL = {
    "hidden_size": 64,
    "num_hidden_layers": 8,
    "vocab_size": 160,
    "unpadded_vocab_size": 150,
    "model_max_length": 4096,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 16,
    "sliding_window_size": 6,
    "d_rel": 4,
    "rel_extent": 8,
    "log_scaling_n_floor": 6,
    "log_scaling_alpha": 0.5,
    "qk_l2_clip_threshold": 4.0,
    "rel_l2_clip_threshold": 4.0,
    "rms_norm_eps": 1e-6,
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 2,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": 64,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 2.0,
    "route_scale": 8.0,
    "final_logit_softcapping": 5.0,
    "local_layer_ids": [0, 2, 4, 5, 6],
    "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 8,
                    "is_varloop": False},
    "q_bias": False,
    "o_bias": False,
    "use_value_norm_no_gamma": True,
    "attn_res_normalize_values": True,
    "use_gate_bias": True,
}
MXFP8_LAYERS = (6, 7)
NVFP4_DENOMINATOR = 448.0 * 6.0
PROMPT = 20
STEPS = 5


def hf_config(small: dict) -> Inkling2LoopTextConfig:
    """The same model as transformers' text configuration."""
    layers = small["num_hidden_layers"]
    loop = small["loop_config"]
    return Inkling2LoopTextConfig(
        hidden_size=small["hidden_size"],
        num_hidden_layers=layers,
        vocab_size=small["vocab_size"],
        unpadded_vocab_size=small["unpadded_vocab_size"],
        max_position_embeddings=small["model_max_length"],
        num_attention_heads=small["num_attention_heads"],
        num_key_value_heads=small["num_key_value_heads"],
        head_dim=small["head_dim"],
        swa_num_attention_heads=small["swa_num_attention_heads"],
        swa_num_key_value_heads=small["swa_num_key_value_heads"],
        swa_head_dim=small["swa_head_dim"],
        sliding_window_size=small["sliding_window_size"],
        d_rel=small["d_rel"],
        rel_extent=small["rel_extent"],
        log_scaling_n_floor=small["log_scaling_n_floor"],
        log_scaling_alpha=small["log_scaling_alpha"],
        qk_l2_clip_threshold=small["qk_l2_clip_threshold"],
        rel_l2_clip_threshold=small["rel_l2_clip_threshold"],
        rms_norm_eps=small["rms_norm_eps"],
        conv_kernel_size=small["sconv_kernel_size"],
        n_layers_per_attn_res_block=small["n_layers_per_attn_res_block"],
        n_routed_experts=small["n_routed_experts"],
        num_experts_per_tok=small["num_experts_per_tok"],
        moe_intermediate_size=small["intermediate_size"],
        mlp_gate_softcap=small["mlp_gate_softcap"],
        mlp_up_softcap=small["mlp_up_softcap"],
        route_scale=small["route_scale"],
        final_logit_softcapping=small["final_logit_softcapping"],
        layer_types=[
            "hybrid_sliding" if i in small["local_layer_ids"] else "hybrid" for i in range(layers)
        ],
        loop_layer_index_start=loop["core_start"],
        loop_layer_index_end=loop["core_end"],
        loop_num_passes=loop["num_passes"],
        loop_gate_rank=loop["gate_rank"],
        eos_token_id=1,
    )


def release_config(small: dict) -> dict:
    """config.json in the release's format, with text_config nested."""
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 1,
        "text_config": {"model_type": "inkling2_loop_text", **small},
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }


# ----- Random weights in the release's formats ---------------------------------------------


def normal(generator, *shape, std=1.0, mean=0.0):
    return torch.randn(*shape, generator=generator) * std + mean


def bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(torch.bfloat16)


def nvfp4_matrix(generator, experts: int, rows: int, cols: int, std: float) -> dict:
    """Codes, E4M3 scales per 16 values, amax per expert and one denominator.

    Every byte value appears among the codes, the -0 codes included. The scales and the
    amax give weights of about `std`: an E2M1 code has a mean square of about 9.
    """
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator,
                          dtype=torch.uint8)
    amax = torch.rand(experts, generator=generator) * 4.0 + 2.0
    target = std / 3.0 * NVFP4_DENOMINATOR / amax
    scale = target[:, None, None] * torch.exp2(normal(generator, experts, rows, cols // 16,
                                                     std=0.5))
    return {
        "codes": codes,
        "scale": scale.clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn),
        "amax": amax.float(),
        "denominator": torch.tensor([NVFP4_DENOMINATOR], dtype=torch.float32),
    }


def mxfp8_matrix(generator, experts: int, rows: int, cols: int, std: float) -> dict:
    """E4M3 values and one E8M0 scale per 32 values."""
    values = normal(generator, experts, rows, cols, std=2.0).to(torch.float8_e4m3fn)
    exponent = torch.round(torch.log2(torch.tensor(std / 2.0)))
    scale = 127 + exponent + torch.randint(-1, 2, (experts, rows, cols // 32),
                                           generator=generator)
    return {"values": values, "scale": scale.to(torch.uint8)}


def small_checkpoint(small: dict, generator) -> dict:
    """The tensors of model-00001-of-00001.safetensors for the small model."""
    h = small["hidden_size"]
    heads, kv_heads, d = small["num_attention_heads"], small["num_key_value_heads"], small["head_dim"]
    q_size, kv_size = heads * d, kv_heads * d
    rel = small["d_rel"]
    taps = small["sconv_kernel_size"]
    inter = small["intermediate_size"]
    experts = small["n_routed_experts"]
    rank = small["loop_config"]["gate_rank"]
    loop_start, loop_end = small["loop_config"]["core_start"], small["loop_config"]["core_end"]
    vocab = small["vocab_size"]
    tensors = {}
    p = "model.llm."

    def put(name, value):
        tensors[p + name] = value.contiguous()

    def linear(name, rows, cols, gain=1.0):
        put(name, bf16(normal(generator, rows, cols, std=gain / cols**0.5)))

    def norm(name, size):
        put(name, bf16(normal(generator, size, std=0.1, mean=1.0)))

    put("embed.weight", bf16(normal(generator, vocab, h)))
    norm("embed_norm.weight", h)
    norm("norm.weight", h)
    unembed = normal(generator, vocab, h, std=1.0 / h**0.5)
    unembed[small["unpadded_vocab_size"]:] = 0.0
    put("unembed.weight", bf16(unembed))
    for layer in range(small["num_hidden_layers"]):
        n = f"layers.{layer}."
        window = layer in small["local_layer_ids"]
        linear(n + "attn.wq_du.weight", q_size, h)
        linear(n + "attn.wk_dv.weight", kv_size, h, gain=2.5)
        linear(n + "attn.wv_dv.weight", kv_size, h)
        linear(n + "attn.wr_du.weight", heads * rel, h, gain=2.0)
        linear(n + "attn.gate_attn.weight", q_size, h, gain=2.0)
        linear(n + "attn.wo_ud.weight", h, q_size)
        linear(n + "attn.attn_sink_proj.weight", heads, h)
        put(n + "attn.q_l2_clip.scale", bf16(normal(generator, heads, d, std=0.2, mean=1.0)))
        put(n + "attn.rel_l2_clip.scale", bf16(normal(generator, heads, rel, std=0.2, mean=1.0)))
        put(n + "attn.rel_logits_proj.proj", bf16(normal(generator, rel, small["sliding_window_size"]
                                                         if window else small["rel_extent"])))
        if window:
            put(n + "attn.k_sconv.weight", bf16(normal(generator, kv_size, 1, taps, std=0.4)))
            put(n + "attn.v_sconv.weight", bf16(normal(generator, kv_size, 1, taps, std=0.4)))
            norm(n + "attn_norm.weight", h)
        else:
            put(n + "attn.k_sconv.static_w", bf16(normal(generator, taps, kv_size, std=0.4)))
            put(n + "attn.v_sconv.static_w", bf16(normal(generator, taps, kv_size, std=0.4)))
            linear(n + "attn.k_sconv.weight_proj", kv_heads * taps, h, gain=0.4)
            linear(n + "attn.v_sconv.weight_proj", kv_heads * taps, h, gain=0.4)
            for part in "qkv":
                norm(n + f"{part}_input_norm.weight", h)
        put(n + "attn_sconv.weight", bf16(normal(generator, h, 1, taps, std=0.4)))
        put(n + "mlp_sconv.weight", bf16(normal(generator, h, 1, taps, std=0.4)))
        norm(n + "mlp_norm.weight", h)
        linear(n + "mlp.gate.weight", experts, h, gain=2.0)
        put(n + "mlp.gate.bias", normal(generator, experts, std=0.3))
        if layer in MXFP8_LAYERS:
            for part, rows, cols in (("w13", 2 * inter, h), ("w2", h, inter)):
                m = mxfp8_matrix(generator, experts, rows, cols, std=1.0 / cols**0.5)
                put(n + f"mlp.experts.{part}_weight", m["values"])
                put(n + f"mlp.experts.{part}_weight_scale", m["scale"])
        else:
            for part, rows, cols in (("w13", 2 * inter, h), ("w2", h, inter)):
                m = nvfp4_matrix(generator, experts, rows, cols, std=1.0 / cols**0.5)
                put(n + f"mlp.experts.{part}_weight", m["codes"])
                put(n + f"mlp.experts.{part}_weight_scale", m["scale"])
                put(n + f"mlp.experts.{part}_weight_amax", m["amax"])
                put(n + f"mlp.experts.{part}_weight_outer_scale_denominator", m["denominator"])
        if loop_start <= layer < loop_end:
            for part in ("attn", "k", "v", "mlp"):
                c = n + f"controllers.{part}."
                linear(c + "down_weight", rank, 2 * h)
                linear(c + "forget_weight", h, rank, gain=0.5)
                linear(c + "gain_weight", h, rank, gain=0.5)
    # The block residual queries: attn_queries.i belongs to layer i + 1 (3 queries for a
    # global layer), mlp_queries.i to layer i.
    for layer in range(1, small["num_hidden_layers"]):
        window = layer in small["local_layer_ids"]
        shape = (h,) if window else (3, h)
        put(f"attn_res.attn_queries.{layer - 1}", normal(generator, *shape))
    for layer in range(small["num_hidden_layers"]):
        put(f"attn_res.mlp_queries.{layer}", normal(generator, h))
    put("attn_res.output_query", normal(generator, h))
    loop_layers = loop_end - loop_start
    put("middle_cycle_cross_pass_queries", normal(generator, 2 * loop_layers, h))
    put("middle_cycle_cross_pass_kv_queries", normal(generator, 2 * loop_layers, h))
    return tensors


# ----- Quant fixtures ------------------------------------------------------------------------


def quant_fixtures(generator) -> dict:
    """NVFP4 and MXFP8 expert matrices and transformers' decoded values.

    The op decodes to the dtype of the model's parameter, and to BF16 without a model. A
    float32 parameter keeps every bit of the decoded values, as in a float32 model.
    """
    op = Inkling2LoopDequantizeExperts()
    holder = torch.nn.Module()
    holder.out = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    as_float32 = {"model": holder, "full_layer_name": "out"}
    nvfp4 = nvfp4_matrix(generator, 2, 32, 64, std=0.1)
    # Every code byte once in the first rows, and E4M3 scales with subnormals and the maximum.
    nvfp4["codes"].view(-1)[:256] = torch.arange(256, dtype=torch.uint8)
    edge = torch.tensor([2.0**-9, 2.0**-7, 0.0, 448.0, 1.5, -2.0], dtype=torch.float32)
    nvfp4["scale"].view(-1)[: edge.numel()] = edge.to(torch.float8_e4m3fn)
    sources = ["w", "s", "a", "d"]
    decoded = op.convert(
        {"w": nvfp4["codes"], "s": nvfp4["scale"], "a": nvfp4["amax"], "d": nvfp4["denominator"]},
        sources, ["out"], **as_float32)["out"]
    mxfp8 = mxfp8_matrix(generator, 2, 16, 64, std=0.1)
    finite = torch.tensor([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=torch.uint8)
    mxfp8["values"].view(torch.uint8).view(-1)[: finite.numel()] = finite
    mxfp8["scale"].view(-1)[:4] = torch.tensor([0, 1, 127, 140], dtype=torch.uint8)
    decoded8 = op.convert({"w": mxfp8["values"], "s": mxfp8["scale"]}, ["w", "s", "a", "d"],
                          ["out"], **as_float32)["out"]
    return {
        "nvfp4.codes": nvfp4["codes"],
        "nvfp4.scale": nvfp4["scale"],
        "nvfp4.amax": nvfp4["amax"],
        "nvfp4.denominator": nvfp4["denominator"],
        "nvfp4.decoded": decoded.float(),
        "mxfp8.values": mxfp8["values"],
        "mxfp8.scale": mxfp8["scale"],
        "mxfp8.decoded": decoded8.float(),
    }


# ----- The run of the small model -----------------------------------------------------------


class Recorder:
    """Keeps the inputs and outputs of the modules of one forward pass.

    A loop layer runs several times in one pass, with the same module. The recorder counts
    the decoder layer calls, so "r<run>" names the layer run: 0 to 15 for the small model.
    """

    def __init__(self, model):
        self.tensors = {}
        self.step = 0
        self.run = -1
        self.handles = []
        text = model.model
        for layer in text.layers:
            self.handles.append(layer.register_forward_pre_hook(self.enter_layer, with_kwargs=True))
            self.hook(layer, "layer", self.save_layer)
            self.hook(layer.self_attn, "attn", self.save_attention)
            self.hook(layer.self_attn.q_proj, "attn.q", self.save_output)
            self.hook(layer.self_attn.k_proj, "attn.k", self.save_output)
            self.hook(layer.self_attn.v_proj, "attn.v", self.save_output)
            self.hook(layer.mlp, "moe", self.save_in_out)
            self.hook(layer.mlp.gate, "router", self.save_router)
        self.hook(text.final_input, "final_input", self.save_final)

    def hook(self, module, name, save):
        def fn(module, args, kwargs, output):
            save(name, args, kwargs, output)

        self.handles.append(module.register_forward_hook(fn, with_kwargs=True))

    def key(self, name):
        return f"s{self.step}.r{self.run}.{name}"

    def put(self, key, tensor):
        assert key not in self.tensors, key
        self.tensors[key] = tensor.detach().float().contiguous().clone()

    def enter_layer(self, module, args, kwargs):
        self.run += 1

    def save_layer(self, name, args, kwargs, output):
        self.put(self.key("layer.in"), args[0][0])
        # block_states: [batch, tokens, blocks, hidden] -> [blocks, tokens, hidden]
        self.put(self.key("layer.blocks"), args[1][0].transpose(0, 1))
        messages = args[2] if len(args) > 2 else kwargs.get("messages")
        if messages is not None:
            self.put(self.key("layer.messages"), messages[0].transpose(0, 1))
        self.put(self.key("layer.out"), output[0])

    def save_attention(self, name, args, kwargs, output):
        self.put(self.key("attn.out"), output[0][0])

    def save_output(self, name, args, kwargs, output):
        if isinstance(output, tuple):
            output = output[0]
        out = output[0]
        # [heads, tokens, d] -> [tokens, heads, d]
        self.put(self.key(name), out.transpose(0, 1))

    def save_in_out(self, name, args, kwargs, output):
        self.put(self.key(name + ".in"), args[0][0])
        self.put(self.key(name + ".out"), output[0])

    def save_router(self, name, args, kwargs, output):
        logits, weights, indices = output
        self.put(self.key("router.logits"), logits)
        self.put(self.key("router.weights"), weights)
        self.tensors[self.key("router.experts")] = indices.to(torch.int32).contiguous()

    def save_final(self, name, args, kwargs, output):
        self.tensors[f"s{self.step}.final"] = output[0][0].detach().float().contiguous()

    def close(self):
        for handle in self.handles:
            handle.remove()


def load_small_model(config: dict, checkpoint: dict):
    """transformers reads the small checkpoint with its own conversion rules."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        hf_config(config).save_pretrained(folder)
        save_file(checkpoint, folder / "model.safetensors", metadata={"format": "pt"})
        model, info = Inkling2LoopForCausalLM.from_pretrained(
            folder, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    problems = {k: v for k, v in info.items() if v}
    assert not problems, problems
    return model.eval()


def small_model_fixtures(generator):
    checkpoint = small_checkpoint(SMALL, generator)
    model = load_small_model(SMALL, checkpoint)
    check_layer_mapping(checkpoint, model)
    tokens = torch.randint(0, SMALL["unpadded_vocab_size"], (PROMPT + STEPS,), generator=generator)
    recorder = Recorder(model)
    cache = DynamicCache(config=model.config)
    run = {"tokens": tokens.to(torch.int32)}
    with torch.no_grad():
        for step in range(STEPS + 1):
            recorder.step, recorder.run = step, -1
            ids = tokens[:PROMPT] if step == 0 else tokens[PROMPT + step - 1 : PROMPT + step]
            out = model(input_ids=ids[None], cache=cache, use_cache=True)
            cache = out.cache
            run[f"s{step}.logits"] = out.logits[0].float().contiguous()
    recorder.close()
    run.update(recorder.tensors)
    return checkpoint, run


def small_model_noise() -> None:
    """How far the small model's reference moves from itself under float32 noise.

    The run multiplies the embeddings by (1 + 2^-23 n), n from a normal distribution, three
    times. It prints the largest row error of the last block mix and of the logits against
    small_run.safetensors. inkling2_model_test.cpp sets its limit above these.
    """
    from safetensors.torch import load_file

    checkpoint = load_file(OUT / "small_model.safetensors")
    run = load_file(OUT / "small_run.safetensors")
    model = load_small_model(SMALL, checkpoint)
    tokens = run["tokens"].long()

    def row_error(actual, expected):
        scale = expected.abs().amax(dim=-1, keepdim=True)
        return ((actual - expected).abs() / (1 + scale)).max().item()

    for trial in range(3):
        generator = torch.Generator().manual_seed(trial)
        cache = DynamicCache(config=model.config)
        finals = []
        handle = model.model.final_input.register_forward_hook(
            lambda module, args, output: finals.append(output[0][0].detach().clone()))
        worst_mix = worst_logits = 0.0
        with torch.no_grad():
            for step in range(STEPS + 1):
                ids = tokens[:PROMPT] if step == 0 else tokens[PROMPT + step - 1 : PROMPT + step]
                embedded = model.model.embed_tokens(ids[None])
                embedded = embedded * (1 + 2.0**-23 * torch.randn(embedded.shape, generator=generator))
                out = model(inputs_embeds=embedded, cache=cache, use_cache=True)
                cache = out.cache
                worst_mix = max(worst_mix, row_error(finals[-1], run[f"s{step}.final"]))
                worst_logits = max(worst_logits, row_error(out.logits[0], run[f"s{step}.logits"]))
        handle.remove()
        print(f"trial {trial}: last block mix {worst_mix:.2e}, logits {worst_logits:.2e}")


# ----- Real layers ------------------------------------------------------------------------

CHECKPOINT = ROOT / "models" / "inkling-2-mini"
REAL_OUT = ROOT / "tests" / "data" / "inkling-2-mini" / "layers.safetensors"
# A window and a global layer before the loop, both kinds in the loop (with messages), and
# both kinds with MXFP8 experts after the loop.
REAL_LAYERS = (1, 5, 7, 11, 20, 23)
# The tokens pass the window (1,024) and the extent of the relative bias.
REAL_TOKENS = 1304

# The release's names inside a layer, and transformers' names in its decoder layer module
# (conversion_mapping.py, "inkling2_loop_text"). The experts and the gate bias come apart.
LAYER_NAMES = {
    "attn.wq_du.weight": "self_attn.q_proj.linear.weight",
    "attn.wk_dv.weight": "self_attn.k_proj.linear.weight",
    "attn.wv_dv.weight": "self_attn.v_proj.linear.weight",
    "attn.k_sconv.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "attn.v_sconv.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "attn.k_sconv.static_w": "self_attn.k_proj.sconv.static_weight",
    "attn.v_sconv.static_w": "self_attn.v_proj.sconv.static_weight",
    "attn.k_sconv.weight_proj": "self_attn.k_proj.sconv.weight_proj.weight",
    "attn.v_sconv.weight_proj": "self_attn.v_proj.sconv.weight_proj.weight",
    "attn.rel_logits_proj.proj": "self_attn.relative_position_bias.proj",
    "attn.wr_du.weight": "self_attn.relative_position_bias.linear.weight",
    "attn.q_l2_clip.scale": "self_attn.q_proj.norm.scale",
    "attn.rel_l2_clip.scale": "self_attn.relative_position_bias.norm.scale",
    "attn.wo_ud.weight": "self_attn.o_proj.linear.weight",
    "attn.gate_attn.weight": "self_attn.o_proj.gate_proj.weight",
    "attn.attn_sink_proj.weight": "self_attn.sink_proj.weight",
    "attn_sconv.weight": "post_attention_convolution.conv1d.weight",
    "mlp_sconv.weight": "post_mlp_convolution.conv1d.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "q_input_norm.weight": "q_input_layernorm.weight",
    "k_input_norm.weight": "k_input_layernorm.weight",
    "v_input_norm.weight": "v_input_layernorm.weight",
    "mlp.gate.weight": "mlp.gate.weight",
    "mlp.gate.bias": "mlp.gate.e_score_correction_bias",
}
for _part, _gate in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
    LAYER_NAMES[f"controllers.{_part}.down_weight"] = f"{_gate}_message_gate.down_proj.weight"
    LAYER_NAMES[f"controllers.{_part}.forget_weight"] = f"{_gate}_message_gate.forget_gate_proj.weight"
    LAYER_NAMES[f"controllers.{_part}.gain_weight"] = f"{_gate}_message_gate.message_gate_proj.weight"


def decode_experts(read, base: str) -> torch.Tensor:
    """One expert tensor, decoded by transformers' own ops into float32."""
    from transformers.core_model_loading import Interleave

    holder = torch.nn.Module()
    holder.out = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    sources = [base, base + "_scale", base + "_amax", base + "_outer_scale_denominator"]
    inputs = {name: read(name) for name in sources if read(name) is not None}
    out = Inkling2LoopDequantizeExperts().convert(inputs, sources, ["out"], model=holder,
                                                  full_layer_name="out")["out"]
    if base.endswith("w13_weight"):
        out = Interleave(dim=1).convert({"w": out}, ["w"], ["out"])["out"]
    return out.float()


def layer_state_dict(read, layer: int, config) -> dict:
    """The state dict of transformers' decoder layer `layer`, from the release's tensors.

    read(name) returns the release's tensor "model.llm.<name>", or None.
    """
    state = {}
    prefix = f"layers.{layer}."
    for release, module in LAYER_NAMES.items():
        tensor = read(prefix + release)
        if tensor is not None:
            state[module] = tensor.float()
    state["mlp.experts.gate_up_proj"] = decode_experts(read, prefix + "mlp.experts.w13_weight")
    state["mlp.experts.down_proj"] = decode_experts(read, prefix + "mlp.experts.w2_weight")
    if layer > 0:
        state["attention_input.query"] = read(f"attn_res.attn_queries.{layer - 1}").float()
    state["mlp_input.query"] = read(f"attn_res.mlp_queries.{layer}").float()
    return state


def layer_class(config, layer: int):
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m

    sliding = config.layer_types[layer] == "hybrid_sliding"
    loop = config.loop_layer_index_start <= layer < config.loop_layer_index_end
    return {
        (False, False): m.Inkling2LoopFullDecoderLayer,
        (True, False): m.Inkling2LoopSlidingDecoderLayer,
        (False, True): m.Inkling2LoopFullLoopDecoderLayer,
        (True, True): m.Inkling2LoopSlidingLoopDecoderLayer,
    }[(sliding, loop)]


def build_layer(read, layer: int, config):
    """transformers' decoder layer with the release's weights, in float32."""
    with torch.device("meta"):
        module = layer_class(config, layer)(config, layer)
    module.load_state_dict(layer_state_dict(read, layer, config), strict=True, assign=True)
    return module.eval()


def check_layer_mapping(checkpoint: dict, model) -> None:
    """The mapping above gives the same weights as transformers' own loader."""
    config = model.config
    for layer, module in enumerate(model.model.layers):
        expected = module.state_dict()
        actual = layer_state_dict(lambda n: checkpoint.get("model.llm." + n), layer, config)
        assert expected.keys() == actual.keys(), (layer, expected.keys() ^ actual.keys())
        for name, value in expected.items():
            assert torch.equal(value, actual[name]), (layer, name)


def real_positions() -> torch.Tensor:
    """The positions whose results the fixture keeps: early ones, the window edge, the end."""
    chosen = {0, 1, 2, 3, 4, 63, 511, 1022, 1023, 1024, 1025, 1100, 1200}
    chosen.update(range(REAL_TOKENS - 8, REAL_TOKENS))
    return torch.tensor(sorted(chosen))


def real_tokens() -> torch.Tensor:
    """The tokens of docs/design.md, cut to REAL_TOKENS."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))
    ids = tokenizer.encode((ROOT / "docs" / "design.md").read_text(), add_special_tokens=False).ids
    assert len(ids) >= REAL_TOKENS, f"docs/design.md gives only {len(ids)} tokens"
    return torch.tensor(ids[:REAL_TOKENS])


def shifted(x: torch.Tensor, back: int) -> torch.Tensor:
    """Row t of the result is row max(t - back, 0) of x."""
    index = (torch.arange(x.size(0)) - back).clamp(min=0)
    return x[index]


def real_layer_inputs(base: torch.Tensor, layer: int, config):
    """The inputs of a real layer, made from the normed embeddings of the tokens.

    The real inputs of a deep layer depend on every layer before it. The gate gives each
    layer inputs that the C++ test can build the same way: the running sum is the normed
    embedding, block b is that embedding b + 1 tokens back, and message m is that
    embedding m + 5 tokens back. The block count is the one that the layer gets in the
    model. Loop layers get messages, as in the second and third passes.
    """
    blocks = torch.stack([shifted(base, b + 1) for b in range((layer + 5) // 6)], dim=1)
    looped = config.loop_layer_index_start <= layer < config.loop_layer_index_end
    messages = torch.stack([shifted(base, m + 5) for m in range(4)], dim=1) if looped else None
    return base, blocks, messages


def run_real_layer(module, layer: int, config, base: torch.Tensor) -> dict:
    """One pass of the layer over all tokens, with the results at real_positions()."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    hidden, blocks, messages = real_layer_inputs(base, layer, config)
    x = hidden[None]
    positions = torch.arange(x.size(1))[None]
    sliding = config.layer_types[layer] == "hybrid_sliding"
    mask_kwargs = {"config": config, "inputs_embeds": x, "attention_mask": None, "cache": None,
                   "position_ids": positions}
    mask = (create_sliding_window_causal_mask if sliding else create_causal_mask)(**mask_kwargs)
    record = {}

    def keep(name):
        def fn(mod, args, output):
            if name == "router":
                logits, weights, experts = output
                record["router.logits"] = logits[real_positions()]
                record["router.weights"] = weights[real_positions()]
                record["router.experts"] = experts[real_positions()].to(torch.int32)
            elif name == "moe":
                record["moe.in"] = args[0][0][real_positions()]
                record["moe.out"] = output[0][real_positions()]
            else:
                record["attn.out"] = output[0][0][real_positions()]
        return fn

    handles = [module.self_attn.register_forward_hook(keep("attn")),
               module.mlp.register_forward_hook(keep("moe")),
               module.mlp.gate.register_forward_hook(keep("router"))]
    args = [x, blocks[None]] + ([messages[None]] if messages is not None else [])
    with torch.no_grad():
        out = module(*args, attention_mask=mask,
                     relative_distance=get_relative_distance(x, None, is_sliding=sliding),
                     conv_mask=None, cache=None, position_ids=positions)
    for handle in handles:
        handle.remove()
    record["out"] = out[0][real_positions()]
    return {f"layer{layer}.{k}": (v if v.dtype == torch.int32 else v.float()).contiguous()
            for k, v in record.items()}


def real_layer_fixtures(transform=None) -> dict:
    """Each layer of REAL_LAYERS on inputs from real text, at real_positions().

    If transform is not None, it changes the normed embeddings first (real_layer_noise).
    """
    from safetensors import safe_open
    from transformers import Inkling2LoopConfig

    config = Inkling2LoopConfig.from_pretrained(CHECKPOINT).text_config
    config._attn_implementation = "eager"
    ids = real_tokens()
    out = {"ids": ids.to(torch.int32), "positions": real_positions().to(torch.int32)}
    with safe_open(CHECKPOINT / "model-00001-of-00001.safetensors", framework="pt") as f:
        keys = set(f.keys())

        def read(name):
            key = "model.llm." + name
            return f.get_tensor(key) if key in keys else None

        embed = f.get_slice("model.llm.embed.weight")
        rows = torch.stack([embed[i : i + 1][0] for i in ids.tolist()]).float()
        weight = read("embed_norm.weight").float()
        variance = rows.pow(2).mean(-1, keepdim=True)
        base = weight * (rows * torch.rsqrt(variance + config.rms_norm_eps))
        if transform is not None:
            base = transform(base)
        for layer in REAL_LAYERS:
            module = build_layer(read, layer, config)
            out.update(run_real_layer(module, layer, config, base))
            del module
            print(f"layer {layer}: done")
    return out


def real_layer_noise() -> None:
    """Measures how far the reference moves from itself under float32 noise in its input.

    The C++ port sums in other orders than torch, so its values differ from the reference's
    by float32 noise. The model can amplify such a difference, for example at a near tie in
    a token's choice of experts. This run multiplies the embeddings by (1 + 2^-23 n), n
    from a normal distribution, and prints the lowest cosine and the largest row error of
    each kept result against the --real values. The gate's limits sit above these.
    """
    from safetensors.torch import load_file

    reference = load_file(REAL_OUT)
    generator = torch.Generator().manual_seed(1)

    def noisy_base(base):
        return base * (1 + 2.0**-23 * torch.randn(base.shape, generator=generator))

    moved = real_layer_fixtures(transform=noisy_base)
    for key, value in reference.items():
        if not key.startswith("layer") or key.endswith("experts"):
            continue
        a, e = moved[key].flatten(1).double(), value.flatten(1).double()
        cosine = ((a * e).sum(1) / (a.norm(dim=1) * e.norm(dim=1))).min().item()
        error = ((a - e).abs().amax(1) / (1 + e.abs().amax(1))).max().item()
        print(f"{key}: lowest cosine 1 - {1 - cosine:.2e}, largest row error {error:.2e}")
    for layer in REAL_LAYERS:
        key = f"layer{layer}.router.experts"
        same = sum(set(x.tolist()) == set(y.tolist()) for x, y in zip(moved[key], reference[key]))
        print(f"{key}: {len(reference[key]) - same} positions chose other experts")


def write(tensors: dict, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path)
    print(f"{path.relative_to(ROOT)}: {len(tensors)} tensors, {path.stat().st_size:,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--real", action="store_true", help="run the real layers instead")
    parser.add_argument("--noise", action="store_true",
                        help="measure the reference against itself under float32 noise")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float32)
    if args.noise:
        (real_layer_noise if args.real else small_model_noise)()
        return
    if args.real:
        write(real_layer_fixtures(), REAL_OUT)
        return
    generator = torch.Generator().manual_seed(20261125)
    write(quant_fixtures(generator), OUT / "quant.safetensors")
    checkpoint, run = small_model_fixtures(generator)
    (OUT / "small_config.json").write_text(json.dumps(release_config(SMALL), indent=2) + "\n")
    write(checkpoint, OUT / "small_model.safetensors")
    write(run, OUT / "small_run.safetensors")


if __name__ == "__main__":
    main()
