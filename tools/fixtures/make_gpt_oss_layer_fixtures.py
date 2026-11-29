"""Writes the one-layer and the full-model reference for tests/model/gpt_oss_layer_test.cpp.

The design doc's "one layer" gate compares a layer of the engine with transformers on the
same input (cosine similarity of at least 0.9999). This script runs transformers' own
GptOssDecoderLayer for layers 0 (sliding window) and 1 (full attention) in float32, on the
real embeddings of the first 160 tokens of bench/prompts/p1024.txt. 160 is more than the
128-token window, so the window matters for the last 32 positions of layer 0. Layer 1 reads
the output of layer 0, as in the model.

It needs torch (the "fixtures" dependency group) and the downloaded weights:

    uv run --group fixtures tools/fixtures/make_gpt_oss_layer_fixtures.py

The experts are dequantized with transformers' convert_moe_packed_tensors, the function
that transformers itself uses when it loads MXFP4 weights without GPU kernels. The output
goes to tests/data/gpt-oss-20b/layers.safetensors (in git through Git LFS):

    tokens            [160]        int32 token IDs
    layer<L>.input    [160, 2880]  float32 residual stream into layer L
    layer<L>.output   [160, 2880]  float32 residual stream out of layer L
    layer<L>.experts  [160, 4]     int32 experts chosen per token, best first

With --all it runs all 24 layers in the same way, one after the other, then the final norm
and the output head: the design doc's "full model, teacher forced" level (ADR-014). The
model never sits in memory whole, so the Mac needs no 40 GB. The output goes to
tests/data/gpt-oss-20b/model.safetensors:

    tokens            [160]          int32 token IDs
    hidden<L>         [160, 2880]    float32 residual stream into layer L; hidden24 is the
                                     stream out of the last layer
    layer<L>.experts  [160, 4]       int32 experts chosen per token, best first
    logits            [160, 201088]  float32 output head on the final norm of hidden24

About 5 GB of memory: one layer's experts in float32 are 3.2 GB, the output head 2.3 GB.
"""

import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import GptOssConfig
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
from transformers.models.gpt_oss.modeling_gpt_oss import (
    GptOssDecoderLayer,
    GptOssRMSNorm,
    GptOssRotaryEmbedding,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "gpt-oss-20b"
DATA = ROOT / "tests" / "data" / "gpt-oss-20b"
TOKENS = 160


class Checkpoint:
    def __init__(self):
        index = json.loads((MODEL / "model.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]

    def get(self, name: str) -> torch.Tensor:
        with safe_open(MODEL / self.weight_map[name], framework="pt") as f:
            return f.get_tensor(name)


def layer_state(checkpoint: Checkpoint, layer: int) -> dict:
    prefix = f"model.layers.{layer}."
    state = {}
    for name in checkpoint.weight_map:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if suffix.endswith(("_blocks", "_scales")):
            continue
        state[suffix] = checkpoint.get(name).to(torch.float32)
    for proj in ["gate_up_proj", "down_proj"]:
        blocks = checkpoint.get(f"{prefix}mlp.experts.{proj}_blocks")
        scales = checkpoint.get(f"{prefix}mlp.experts.{proj}_scales")
        state[f"mlp.experts.{proj}"] = convert_moe_packed_tensors(
            blocks, scales, dtype=torch.float32
        )
    return state


def causal_mask(sliding_window: int | None) -> torch.Tensor:
    q = torch.arange(TOKENS)[:, None]
    k = torch.arange(TOKENS)[None, :]
    allowed = k <= q
    if sliding_window is not None:
        allowed &= k > q - sliding_window  # transformers' sliding_window_overlay
    mask = torch.zeros(TOKENS, TOKENS)
    mask[~allowed] = torch.finfo(torch.float32).min
    return mask[None, None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--all", action="store_true", help="all layers, the final norm and the logits"
    )
    args = parser.parse_args()

    config = GptOssConfig.from_pretrained(MODEL)
    layers = range(config.num_hidden_layers) if args.all else [0, 1]
    out_path = DATA / ("model.safetensors" if args.all else "layers.safetensors")
    config._attn_implementation = "eager"
    checkpoint = Checkpoint()

    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    text = (ROOT / "bench" / "prompts" / "p1024.txt").read_text(encoding="utf-8")
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:TOKENS]
    token_ids = torch.tensor(ids, dtype=torch.long)

    embedding = checkpoint.get("model.embed_tokens.weight")
    hidden = embedding[token_ids].to(torch.float32)[None]  # [1, T, H]
    del embedding

    rope = GptOssRotaryEmbedding(config)
    position_ids = torch.arange(TOKENS)[None]
    cos, sin = rope(hidden, position_ids)

    tensors = {"tokens": token_ids.to(torch.int32)}
    for layer_index in layers:
        layer = GptOssDecoderLayer(config, layer_index).to(torch.float32)
        missing, unexpected = layer.load_state_dict(
            layer_state(checkpoint, layer_index), strict=False
        )
        assert not missing and not unexpected, (missing, unexpected)
        layer.eval()

        chosen = {}

        def keep_choice(module, inputs, output, chosen=chosen):
            chosen["experts"] = output[2]  # router_indices, best first

        hook = layer.mlp.router.register_forward_hook(keep_choice)
        sliding = config.layer_types[layer_index] == "sliding_attention"
        with torch.no_grad():
            out = layer(
                hidden,
                attention_mask=causal_mask(config.sliding_window if sliding else None),
                position_ids=position_ids,
                position_embeddings=(cos, sin),
            )
        hook.remove()
        out = out[0] if isinstance(out, tuple) else out
        if args.all:
            tensors[f"hidden{layer_index}"] = hidden[0].clone()
        else:
            tensors[f"layer{layer_index}.input"] = hidden[
                0
            ].clone()  # not shared with layer L-1
            tensors[f"layer{layer_index}.output"] = out[0].clone()
        tensors[f"layer{layer_index}.experts"] = (
            chosen["experts"].to(torch.int32).contiguous()
        )
        hidden = out
        del layer
        print(f"layer {layer_index}: done")

    if args.all:
        tensors[f"hidden{config.num_hidden_layers}"] = hidden[0].clone()
        norm = GptOssRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(
            torch.float32
        )
        norm.weight.data = checkpoint.get("model.norm.weight").to(torch.float32)
        lm_head = checkpoint.get("lm_head.weight").to(torch.float32)
        with torch.no_grad():
            tensors["logits"] = (norm(hidden)[0] @ lm_head.T).contiguous()
        del lm_head
        print("output head: done")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
