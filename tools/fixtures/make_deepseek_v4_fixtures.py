"""Writes the DeepSeek-V4 reference values for the tests in tests/model/deepseek_v4_*_test.cpp.

The values come from DeepSeek's own reference code, inference/model.py of the
DeepSeek-V4-Flash-0731 checkpoint, run on the CPU in float32 (ADR-042). That file imports
its GPU kernels from inference/kernel.py, which needs tilelang and CUDA. This script puts a
CPU stand-in for that module into sys.modules before it imports model.py. Each stand-in is a
PyTorch transcription of one tilelang kernel, adapted from mini-infer's
tests/unit/models/deepseek_v4/_v4_reference_helpers.py:

    act_quant          FP8 E4M3 in blocks, power-of-two scales (scale_fmt "ue8m0")
    fp4_act_quant      FP4 E2M1 in blocks of 32, power-of-two scales
    fp8_gemm           FP8 x FP8, one float32 sum per 128-wide K tile, then the two scales
    fp4_gemm           FP8 x FP4, one float32 sum per 32-wide K tile, then the two scales
    sparse_attn        attention over gathered rows, with the sink in the softmax sum
    hc_split_sinkhorn  the hyper-connection mix with its Sinkhorn normalization

rotate_activation calls the CUDA-only fast_hadamard_transform package, so the script
replaces it with the butterflies of the fast transform, in the order of the C++ port.

model.py and kernel.py come with the downloaded checkpoint. The script imports model.py
from there; read it before you run the script on a new download. Run it from the
repository root:

    uv run --group fixtures tools/fixtures/make_deepseek_v4_fixtures.py

The output files in tests/fixtures/deepseek_v4/ are small, and the repository keeps them:

    quant.safetensors        the FP8 and FP4 round trips and the Hadamard transform
    rope.safetensors         the two RoPE tables and the rotation of queries and keys
    hc.safetensors           the hyper-connections around a layer and before the head
    linear.safetensors       products with an FP8 and an FP4 weight matrix
    window.safetensors       a window attention layer: a 20-token prompt pass, then 3
                             decode steps
    small_model.safetensors  a 4-layer model with random weights, with the names and
                             formats of the real checkpoint. Its layers have the 4 layer
                             kinds of V4-Flash.
    small_run.safetensors    one run of that model: a 30-token prompt, then 6 decode steps,
                             with each layer's input, outputs, routing and cache entries
    dspark_model.safetensors the DSpark tensors ("mtp.*"), the embedding and the head of a
                             4-layer model with 3 DSpark stages and random weights (ADR-063)
    dspark_run.safetensors   one run of that model as the reference's own test runs it: a
                             30-token prompt, then 6 decode steps, each followed by
                             forward_spec. It keeps main_hidden of every position, and the
                             drafts, logits, confidence and expert choices of each step

With --dspark, the script writes only the two DSpark files.

With --real, the script runs layers 0, 2, 3 and 4 of the downloaded checkpoint, one at a
time, on the embeddings of 2,310 tokens of real text, and writes the results at 37
positions to tests/data/deepseek-v4-flash/layers.safetensors (20 MB, Git LFS). On the M5
Pro that takes 72 s and up to 8.5 GB of memory, and a second run writes the same bytes:

    uv run --group fixtures tools/fixtures/make_deepseek_v4_fixtures.py --real

With --noise, it runs the same layers with their input moved by float32 noise and prints
how far the reference moves from the --real values (ADR-044).

With --model, it runs the whole model (all 43 layers and the output head) on a prompt of
301 tokens, then 3 decode steps, with one layer's weights in memory at a time. It writes
the logits of each pass and the last token's streams after each layer to
tests/data/deepseek-v4-flash/model.safetensors (13 MB, Git LFS). That takes 387 s and up
to 6.9 GB on the M5 Pro. With --model --noise, it prints how far the whole reference
moves from those values when its input moves by float32 noise (ADR-045).
"""

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import types

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "deepseek-v4-flash-0731"
OUT = ROOT / "tests" / "fixtures" / "deepseek_v4"

E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


# ----- CPU stand-ins for inference/kernel.py -----------------------------------------------


def pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    """fast_round_scale: 2^ceil(log2(x)) from the float32 bits, as the kernel computes it."""
    bits = x.float().contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((exponent + 127) << 23).view(torch.float32)


def cast_to_e2m1(y: torch.Tensor) -> torch.Tensor:
    """The nearest E2M1 value of y in [-6, 6], ties to the even code (the CUDA cast)."""
    distance = (y.abs().unsqueeze(-1) - E2M1_GRID).abs()
    nearest = distance == distance.amin(dim=-1, keepdim=True)
    codes = torch.arange(8)
    none = torch.full_like(codes, 99)
    even = torch.where(nearest & (codes % 2 == 0), codes, none).amin(dim=-1)
    first = torch.where(nearest, codes, none).amin(dim=-1)
    return torch.sign(y) * E2M1_GRID[torch.where(even < 99, even, first)]


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    n = x.size(-1)
    assert n % block_size == 0
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scale = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    if scale_fmt is not None:
        scale = pow2_ceil(scale)
    codes = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if not inplace:
        return codes.reshape(x.shape), scale.reshape(*x.shape[:-1], -1).to(scale_dtype)
    x.copy_((codes.float() * scale).reshape(x.shape).to(x.dtype))
    return x


def fp4_act_quant(x, block_size=32, inplace=False):
    assert inplace, "fp4_act_quant(inplace=False) is not on the inference path"
    n = x.size(-1)
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(6.0 * 2.0**-126)
    scale = pow2_ceil(amax * torch.tensor(1.0 / 6.0, dtype=torch.float32))
    codes = cast_to_e2m1((blocks / scale).clamp(-6.0, 6.0))
    x.copy_((codes * scale).reshape(x.shape).to(x.dtype))
    return x


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
    k = a.size(-1)
    m, n = a.numel() // k, b.size(0)
    a_codes = a.float().reshape(m, k)
    a_scale = a_s.float().reshape(m, k // 128)
    b_scale = b_s.float().repeat_interleave(128, dim=0)[:n]
    b_codes = b.float()
    out = torch.zeros(m, n)
    for tile in range(k // 128):
        cols = slice(tile * 128, (tile + 1) * 128)
        out += (a_codes[:, cols] @ b_codes[:, cols].T) * (
            a_scale[:, tile, None] * b_scale[None, :, tile]
        )
    return out.reshape(*a.shape[:-1], n).to(torch.get_default_dtype())


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    as_bytes = packed.view(torch.uint8)
    nibbles = torch.stack([as_bytes & 0x0F, as_bytes >> 4], dim=-1).flatten(-2).long()
    magnitude = E2M1_GRID[nibbles & 0x7]
    return torch.where(nibbles & 0x8 != 0, -magnitude, magnitude)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
    k = a.size(-1)
    m, n = a.numel() // k, b.size(0)
    a_codes = a.float().reshape(m, k)
    a_scale = a_s.float().reshape(m, k // 128)
    b_values = unpack_e2m1(b)
    b_scale = b_s.float()
    out = torch.zeros(m, n)
    for tile in range(k // 32):
        cols = slice(tile * 32, (tile + 1) * 32)
        out += (a_codes[:, cols] @ b_values[:, cols].T) * a_scale[:, tile // 4, None] * (
            b_scale[None, :, tile]
        )
    return out.reshape(*a.shape[:-1], n).to(torch.get_default_dtype())


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=128):
    """The kernel's result: softmax over the gathered rows plus the sink, rows -1 left out.

    It works on `chunk` queries at a time, which bounds the memory of the gathered rows.
    """
    m = q.size(1)
    if m > chunk:
        return torch.cat([
            sparse_attn(q[:, i : i + chunk], kv, attn_sink, topk_idxs[:, i : i + chunk],
                        softmax_scale, chunk)
            for i in range(0, m, chunk)
        ], dim=1)
    b, m, h, d = q.shape
    pad = topk_idxs < 0
    idxs = topk_idxs.clamp(min=0).long()
    gathered = torch.gather(
        kv.unsqueeze(1).expand(-1, m, -1, -1), 2, idxs.unsqueeze(-1).expand(-1, -1, -1, d)
    )
    scores = torch.einsum("bmhd,bmkd->bhmk", q.float(), gathered.float()) * softmax_scale
    scores = scores.masked_fill(pad.unsqueeze(1), float("-inf"))
    sink = attn_sink.float().view(1, h, 1, 1).expand(b, -1, m, 1)
    weights = torch.cat([scores, sink], dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("bhmk,bmkd->bmhd", weights, gathered.float()).to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """hc_split_sinkhorn_kernel, step by step."""
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = mixes[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]
    comb = comb.unflatten(-1, (hc, hc))
    comb = torch.exp(comb - comb.amax(dim=-1, keepdim=True))
    comb = comb / comb.sum(dim=-1, keepdim=True) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """hadamard_transform(x, scale=d**-0.5): x times the Sylvester-order Hadamard matrix.

    The butterflies of the fast Walsh-Hadamard transform: step h pairs value j with value
    j + h. The CUDA kernel sums in an order of its own. This order is the one of the C++
    port, so the two give the same bits and an FP4 rounding after the transform cannot
    land on another value only because of the sum order.
    """
    d = x.size(-1)
    shape = x.shape
    y = x.float().reshape(-1, d)
    h = 1
    while h < d:
        pairs = y.view(-1, d // (2 * h), 2, h)
        y = torch.stack([pairs[:, :, 0] + pairs[:, :, 1], pairs[:, :, 0] - pairs[:, :, 1]], dim=2)
        y = y.reshape(-1, d)
        h *= 2
    return (y * d**-0.5).reshape(shape).to(x.dtype)


def load_reference(checkpoint: pathlib.Path) -> types.ModuleType:
    """Imports the checkpoint's inference/model.py with the CPU kernels, in float32."""
    kernel = types.ModuleType("kernel")
    for function in (act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn, hc_split_sinkhorn):
        setattr(kernel, function.__name__, function)
    sys.modules["kernel"] = kernel
    spec = importlib.util.spec_from_file_location(
        "deepseek_v4_reference", checkpoint / "inference" / "model.py"
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    reference.rotate_activation = rotate_activation
    # What Transformer.__init__ sets for a released checkpoint, except the float32 default.
    reference.default_dtype = torch.float8_e4m3fn
    reference.scale_fmt = "ue8m0"
    reference.scale_dtype = torch.float8_e8m0fnu
    torch.set_default_dtype(torch.float32)
    return reference


# ----- The fixtures -----------------------------------------------------------------------


def quant_fixtures(reference: types.ModuleType, generator: torch.Generator) -> dict:
    """Blocks with amax from 2^-30 to 2^20, a zero block, and rounding ties."""
    rows = []
    for exponent in range(-30, 21, 5):
        rows.append(torch.randn(512, generator=generator) * 2.0**exponent)
    rows.append(torch.zeros(512))
    # Scale 1 for the first 128 values (amax 300). The others sit halfway between two
    # E4M3 values: the cast must pick the even code.
    ties = torch.zeros(512)
    ties[0] = 300.0
    ties[1:9] = torch.tensor([1.0625, 2.125, 17.0, 3 * 2.0**-10, 5 * 2.0**-10, 0.0, -1.0625, -17.0])
    rows.append(ties)
    x = torch.stack(rows)

    fp8_128 = x.clone()
    reference.act_quant(fp8_128, 128, "ue8m0", torch.float8_e8m0fnu, True)
    fp8_64 = x.clone()
    reference.act_quant(fp8_64, 64, "ue8m0", torch.float8_e8m0fnu, True)
    # FP4 ties: with amax 6 the scale is 1, and 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5 are
    # halfway between two E2M1 values.
    fp4_x = x.clone()
    fp4_x[-1, 32:64] = 0.0
    fp4_x[-1, 32:40] = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    fp4 = fp4_x.clone()
    reference.fp4_act_quant(fp4, 32, True)
    hadamard_x = torch.randn(4, 128, generator=generator)
    hadamard = reference.rotate_activation(hadamard_x)
    return {
        "x": x,
        "fp8_128": fp8_128,
        "fp8_64": fp8_64,
        "fp4_x": fp4_x,
        "fp4": fp4,
        "hadamard_x": hadamard_x,
        "hadamard": hadamard,
    }


ROPE_POSITIONS = [0, 1, 2, 63, 127, 128, 129, 4095, 4096, 65535, 65536, 70000]


def rope_fixtures(reference: types.ModuleType, args: dict, generator: torch.Generator) -> dict:
    """Both tables at chosen positions, and one rotation and its inverse for each."""
    dim = args["rope_head_dim"]
    seqlen = max(ROPE_POSITIONS) + 1
    tables = {
        # Window layers: rope_theta, no YaRN. Compressed layers: compress_rope_theta, YaRN.
        "window": (dim, seqlen, 0, args["rope_theta"], args["rope_factor"],
                   args["beta_fast"], args["beta_slow"]),
        "compressed": (dim, seqlen, args["original_seq_len"], args["compress_rope_theta"],
                       args["rope_factor"], args["beta_fast"], args["beta_slow"]),
    }
    out = {"positions": torch.tensor(ROPE_POSITIONS, dtype=torch.int32)}
    for name, table_args in tables.items():
        freqs_cis = reference.precompute_freqs_cis(*table_args)
        chosen = freqs_cis[ROPE_POSITIONS]
        out[f"{name}.cos"] = chosen.real.contiguous()
        out[f"{name}.sin"] = chosen.imag.contiguous()
        # Queries: [batch 1, positions, 2 heads, dim]. The rotation needs consecutive
        # positions, so it takes the 3 positions from 4095.
        x = torch.randn(1, 3, 2, dim, generator=generator)
        rotated = reference.apply_rotary_emb(x.clone(), freqs_cis[4095:4098])
        restored = reference.apply_rotary_emb(rotated.clone(), freqs_cis[4095:4098], True)
        out[f"{name}.x"] = x
        out[f"{name}.rotated"] = rotated
        out[f"{name}.restored"] = restored
    return out


def hc_fixtures(reference: types.ModuleType, args: dict, generator: torch.Generator) -> dict:
    """hc_pre, hc_post and hc_head of a Block, on random weights of the real sizes' shape."""
    hc, dim, tokens = args["hc_mult"], 256, 5
    mix = (2 + hc) * hc
    block = types.SimpleNamespace(
        norm_eps=args["norm_eps"], hc_mult=hc, hc_sinkhorn_iters=args["hc_sinkhorn_iters"],
        hc_eps=args["hc_eps"],
    )
    x = torch.randn(1, tokens, hc, dim, generator=generator)
    fn = torch.randn(mix, hc * dim, generator=generator) * 0.05
    base = torch.randn(mix, generator=generator) * 0.5
    scale = torch.rand(3, generator=generator) + 0.5
    y, post, comb = reference.Block.hc_pre(block, x, fn, scale, base)
    layer_out = torch.randn(1, tokens, dim, generator=generator)
    mixed = reference.Block.hc_post(block, layer_out, x, post, comb)
    head = reference.Block.hc_head(block, x, fn[:hc], scale[:1], base[:hc])
    return {
        "x": x[0],
        "fn": fn,
        "base": base,
        "scale": scale,
        "pre_y": y[0],
        "post": post[0],
        "comb": comb[0],
        "layer_out": layer_out[0],
        "post_y": mixed[0],
        "head_y": head[0],
    }


def quantize_fp8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """float32 [N, K] -> E4M3 codes [N, K] and E8M0 scales per 128 x 128 tile."""
    n, k = weight.shape
    tiles = weight.view(n // 128, 128, k // 128, 128)
    amax = tiles.abs().amax(dim=(1, 3)).clamp_min(1e-4)
    scale = pow2_ceil(amax * torch.tensor(1.0 / 448.0, dtype=torch.float32))
    codes = (tiles / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.view(n, k), scale.to(torch.float8_e8m0fnu)


def quantize_fp4_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """float32 [N, K] -> packed E2M1 [N, K / 2] and E8M0 scales per 32 values of a row."""
    n, k = weight.shape
    blocks = weight.reshape(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(6.0 * 2.0**-126)
    scale = pow2_ceil(amax * torch.tensor(1.0 / 6.0, dtype=torch.float32))
    values = cast_to_e2m1((blocks / scale).clamp(-6.0, 6.0)).reshape(n, k)
    magnitude = (values.abs().unsqueeze(-1) == E2M1_GRID).int().argmax(dim=-1)
    nibbles = (magnitude + 8 * (values < 0).long()).to(torch.uint8).view(n, k // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed.view(torch.float4_e2m1fn_x2), scale.reshape(n, k // 32).to(torch.float8_e8m0fnu)


def linear_fixtures(reference: types.ModuleType, generator: torch.Generator) -> dict:
    """reference.linear() with an FP8 and an FP4 weight, as the attention and experts use it."""
    x = torch.randn(5, 512, generator=generator)
    x[1] *= 1e-3
    x[2, :128] *= 100.0
    fp8_dense = torch.randn(384, 512, generator=generator) * 0.02
    fp8_dense[128:256] *= 8.0
    fp8_dense[:, 256:384] /= 16.0
    fp4_dense = torch.randn(256, 512, generator=generator) * 0.02
    fp4_dense[64:128] *= 8.0
    out = {"x": x}
    for name, (codes, scales) in (
        ("fp8", quantize_fp8_weight(fp8_dense)),
        ("fp4", quantize_fp4_weight(fp4_dense)),
    ):
        weight = torch.nn.Parameter(codes, requires_grad=False)
        weight.scale = scales
        out[f"{name}.y"] = reference.linear(x, weight)
        out[f"{name}.codes"] = codes.view(torch.uint8)
        out[f"{name}.scales"] = scales.view(torch.uint8)
    return out


# A small model: every size a multiple of 128 where an FP8 tile needs it, a window of 8.
# Its 4 layers have the 4 layer kinds of V4-Flash: window attention with hash routing,
# CSA with hash routing, HCA with scored routing and CSA with scored routing.
SMALL_ARGS = dict(
    max_batch_size=1, max_seq_len=64, vocab_size=512, dim=256, moe_inter_dim=128, n_layers=4,
    n_hash_layers=2, n_heads=4, n_routed_experts=8, n_shared_experts=1, n_activated_experts=2,
    score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0, q_lora_rank=128,
    head_dim=128, rope_head_dim=64, o_groups=2, o_lora_rank=128, window_size=8,
    compress_ratios=(0, 4, 8, 4), compress_rope_theta=160000.0, original_seq_len=32,
    rope_theta=10000.0, rope_factor=16, index_n_heads=4, index_head_dim=128, index_topk=4,
    hc_mult=4, expert_dtype="fp4", dspark_block_size=0,
)


def fill_module(reference: types.ModuleType, module: torch.nn.Module, generator) -> dict:
    """Random weights in the checkpoint's formats. Returns them as the checkpoint stores them.

    FP8 Linear layers get E4M3 codes and E8M0 scales. wo_a gets FP8 too, decoded to float32
    as convert.py decodes it to BF16. Norm weights are near 1, the other floats small.
    """
    stored = {}
    with torch.no_grad():
        for name, sub in module.named_modules():
            if isinstance(sub, reference.Linear):
                dense = torch.randn(sub.out_features, sub.in_features, generator=generator)
                dense *= 2.0 / math.sqrt(sub.in_features)
                codes, scales = quantize_fp8_weight(dense)
                stored[f"{name}.weight"] = codes.view(torch.uint8)
                stored[f"{name}.scale"] = scales.view(torch.uint8)
                if sub.weight.dtype == torch.float8_e4m3fn:
                    sub.weight.data, sub.scale.data = codes, scales
                else:  # wo_a: BF16 in the reference, decoded from FP8
                    tiles = codes.float().view(codes.size(0) // 128, 128, -1, 128)
                    decoded = tiles * scales.float()[:, None, :, None]
                    sub.weight.data = decoded.reshape(codes.shape)
        for name, parameter in module.named_parameters(recurse=False):
            parameter.data = torch.randn(parameter.shape, generator=generator)
            stored[name] = parameter.data
        for name, sub in module.named_modules():
            if isinstance(sub, reference.RMSNorm):
                sub.weight.data = 1.0 + 0.1 * torch.randn(sub.dim, generator=generator)
                stored[f"{name}.weight"] = sub.weight.data
        for buffer in module.buffers():
            if buffer.dtype.is_floating_point and buffer.dim() > 2:
                buffer.zero_()
    return stored


def window_fixtures(reference: types.ModuleType, generator: torch.Generator) -> dict:
    """Attention of layer 0 (compress ratio 0): window attention with the sink."""
    args = reference.ModelArgs(**SMALL_ARGS)
    attention = reference.Attention(0, args)
    stored = fill_module(reference, attention, generator)
    prompt = torch.randn(1, 20, args.dim, generator=generator)
    out = {f"weights.{key}": value for key, value in stored.items()}
    out["prompt"] = prompt[0]
    out["prompt_out"] = attention(prompt, 0)[0]
    steps = torch.randn(3, args.dim, generator=generator)
    out["steps"] = steps
    out["steps_out"] = torch.cat(
        [attention(steps[i].view(1, 1, -1), 20 + i)[0] for i in range(3)]
    )
    return out


def fill_checkpoint(reference: types.ModuleType, model: torch.nn.Module, generator) -> dict:
    """Random weights for a whole model, returned in the dtypes and names of the checkpoint.

    FP8 Linear layers: E4M3 codes and E8M0 scales per 128 x 128 tile. Routed experts: FP4
    codes, two per byte, stored as int8, and E8M0 scales per 32 values. wo_a: FP8 in the
    checkpoint, decoded for the module as convert.py does. The float Linear layers
    (compressors, weights_proj), the norms, the router and the embeddings: BF16 in the
    checkpoint, float32 in the module. The rest: float32, and tid2eid: int64.
    """
    stored, done = {}, set()
    with torch.no_grad():
        for name, sub in model.named_modules():
            if isinstance(sub, reference.Linear):
                dense = torch.randn(sub.out_features, sub.in_features, generator=generator)
                dense *= 2.0 / math.sqrt(sub.in_features)
                if ".ffn." in f".{name}." and name.endswith(("w1", "w3")):
                    dense *= 3.0  # so that some expert inputs pass swiglu_limit
                dtype = sub.weight.dtype
                if dtype == torch.float4_e2m1fn_x2:
                    codes, scales = quantize_fp4_weight(dense)
                    sub.weight.data, sub.scale.data = codes, scales
                    stored[f"{name}.weight"] = codes.view(torch.int8)
                    stored[f"{name}.scale"] = scales
                elif dtype == torch.float8_e4m3fn or name.endswith("wo_a"):
                    codes, scales = quantize_fp8_weight(dense)
                    stored[f"{name}.weight"] = codes
                    stored[f"{name}.scale"] = scales
                    if dtype == torch.float8_e4m3fn:
                        sub.weight.data, sub.scale.data = codes, scales
                    else:
                        tiles = codes.float().view(codes.size(0) // 128, 128, -1, 128)
                        decoded = tiles * scales.float()[:, None, :, None]
                        sub.weight.data = decoded.reshape(codes.shape)
                else:
                    values = dense.bfloat16()
                    sub.weight.data = values.float()
                    stored[f"{name}.weight"] = values
                done.update({f"{name}.weight", f"{name}.scale"})
            elif isinstance(sub, reference.RMSNorm):
                values = (1.0 + 0.1 * torch.randn(sub.dim, generator=generator)).bfloat16()
                sub.weight.data = values.float()
                stored[f"{name}.weight"] = values
                done.add(f"{name}.weight")
        for name, parameter in model.named_parameters():
            if name in done:
                continue
            shape = parameter.shape
            if name.endswith("tid2eid"):
                experts = torch.stack([
                    torch.randperm(SMALL_ARGS["n_routed_experts"], generator=generator)[: shape[1]]
                    for _ in range(shape[0])
                ])
                parameter.data = experts.int()
                stored[name] = experts.long()
                continue
            if name.endswith(("gate.weight", "embed.weight", "head.weight", "markov_w1.weight",
                              "markov_w2.weight")):
                embedding = name.endswith(("embed.weight", "markov_w1.weight"))
                scale = 1.0 if embedding else 2.0 / math.sqrt(shape[-1])
                values = (torch.randn(shape, generator=generator) * scale).bfloat16()
                parameter.data = values.float()
                stored[name] = values
                continue
            if name.endswith("_fn"):
                values = torch.randn(shape, generator=generator) * 0.05
            elif name.endswith("_base"):
                values = torch.randn(shape, generator=generator) * 0.5
            elif name.endswith("_scale"):
                values = torch.rand(shape, generator=generator) + 0.5
            elif name.endswith("gate.bias"):
                values = torch.randn(shape, generator=generator) * 0.1
            else:  # attn_sink, ape
                values = torch.randn(shape, generator=generator)
            parameter.data = values
            stored[name] = values
    return stored


SMALL_PROMPT, SMALL_STEPS = 30, 6


def capture_layers(model: torch.nn.Module, selected=None) -> tuple[dict, list]:
    """Hooks that record what each block reads and writes, at the selected positions.

    selected: the token positions to keep, or None for every position. Returns the dict
    of recorded lists and the hook handles.
    """
    record: dict = {}

    def keep(key, tensor, start):
        positions = torch.arange(start, start + tensor.size(1))
        rows = tensor[0] if selected is None else tensor[0][torch.isin(positions, selected)]
        record.setdefault(key, []).append(rows.detach().clone())

    handles = []
    for index, block in enumerate(model.layers if hasattr(model, "layers") else [model]):
        layer = block.layer_id
        state = {}

        def block_pre(module, args, layer=layer, state=state):
            state["start"] = args[1]
            keep(f"layer{layer}.x", args[0], args[1])

        def block_post(module, args, output, layer=layer, state=state):
            keep(f"layer{layer}.out", output, state["start"])

        def attn_post(module, args, output, layer=layer, state=state):
            keep(f"layer{layer}.attn_out", output, state["start"])

        def ffn_pre(module, args, layer=layer, state=state):
            keep(f"layer{layer}.ffn_in", args[0], state["start"])

        def ffn_post(module, args, output, layer=layer, state=state):
            keep(f"layer{layer}.ffn_out", output, state["start"])

        def gate_post(module, args, output, layer=layer, state=state):
            weights, indices = output
            keep(f"layer{layer}.route_weights", weights.unsqueeze(0), state["start"])
            keep(f"layer{layer}.route_experts", indices.int().unsqueeze(0), state["start"])

        def indexer_post(module, args, output, layer=layer, state=state):
            offset = args[3]
            entries = torch.where(output >= 0, output - offset, -1).int()
            pad = module.index_topk - entries.size(-1)
            if pad > 0:
                entries = F.pad(entries, (0, pad), value=-1)
            keep(f"layer{layer}.chosen", entries, state["start"])

        handles.append(block.register_forward_pre_hook(block_pre))
        handles.append(block.register_forward_hook(block_post))
        handles.append(block.attn.register_forward_hook(attn_post))
        handles.append(block.ffn.register_forward_pre_hook(ffn_pre))
        handles.append(block.ffn.register_forward_hook(ffn_post))
        handles.append(block.ffn.gate.register_forward_hook(gate_post))
        if getattr(block.attn, "indexer", None) is not None:
            handles.append(block.attn.indexer.register_forward_hook(indexer_post))
    return record, handles


def compressed_entries(block: torch.nn.Module, end: int) -> dict:
    """The compressed cache entries that a block made for positions [0, end)."""
    attn, layer = block.attn, block.layer_id
    out = {}
    if attn.compress_ratio:
        count = end // attn.compress_ratio
        out[f"layer{layer}.entries"] = attn.kv_cache[0, attn.window_size : attn.window_size + count]
        if attn.indexer is not None:
            out[f"layer{layer}.index_entries"] = attn.indexer.kv_cache[0, :count]
    return out


def small_model_fixtures(reference: types.ModuleType, generator: torch.Generator):
    """A 4-layer model with random weights: its checkpoint, and one run through it.

    The run reads a prompt of SMALL_PROMPT tokens from position 0, then SMALL_STEPS decode
    steps of one token. It records each block's input and output streams, its attention
    and expert outputs, its routing, and for CSA layers the entries that the indexer
    picks. It also keeps the compressed cache entries and the last token's logits of
    each pass.
    """
    args = reference.ModelArgs(**SMALL_ARGS)
    model = reference.Transformer(args)
    reference.default_dtype = torch.float8_e4m3fn
    torch.set_default_dtype(torch.float32)
    checkpoint = fill_checkpoint(reference, model, generator)
    total = SMALL_PROMPT + SMALL_STEPS
    ids = torch.randint(0, args.vocab_size, (1, total), generator=generator)

    record, handles = capture_layers(model)
    logits = [model(ids[:, :SMALL_PROMPT], 0)[1]]
    for position in range(SMALL_PROMPT, total):
        logits.append(model(ids[:, position : position + 1], position)[1])
    for handle in handles:
        handle.remove()
    run = {key: torch.cat(value) for key, value in record.items()}
    for block in model.layers:
        run.update(compressed_entries(block, total))
    run["ids"] = ids[0].int()
    run["logits"] = torch.cat(logits)
    return checkpoint, run


# The small model with 3 DSpark stages after its 4 layers (ADR-063). The stages read the mean
# streams of layers 1 to 3. A Markov rank other than dim catches mixed-up shapes. Temperature
# 0 makes the reference's sample() an argmax, for the main model and the drafts.
DSPARK_ARGS = dict(
    SMALL_ARGS, compress_ratios=(0, 4, 8, 4, 0, 0, 0), n_mtp_layers=3, dspark_block_size=5,
    dspark_noise_token_id=500, dspark_target_layer_ids=(1, 2, 3), dspark_markov_rank=64,
    temperature=0.0,
)


def dspark_fixtures(reference: types.ModuleType, generator: torch.Generator):
    """The DSpark drafter of a small model: its tensors, and one run as in model.py's own test.

    The prompt pass fills the drafter's window from main_hidden of every prompt position
    (forward_spec at start_pos 0). Each decode step reads one token, then drafts a block from
    the main model's next token. The run keeps main_hidden of every position, the streams of
    every layer at the last position, and per step the next token, the drafts, their logits
    with the Markov bias, the confidence values and each stage's expert choices.
    """
    args = reference.ModelArgs(**DSPARK_ARGS)
    model = reference.Transformer(args)
    reference.default_dtype = torch.float8_e4m3fn
    torch.set_default_dtype(torch.float32)
    checkpoint = fill_checkpoint(reference, model, generator)
    total = SMALL_PROMPT + SMALL_STEPS
    ids = torch.randint(0, args.vocab_size, (1, total), generator=generator)

    experts = {stage: [] for stage in range(args.n_mtp_layers)}
    handles = [
        block.ffn.gate.register_forward_hook(
            lambda module, inputs, output, stage=stage: experts[stage].append(output[1].int()))
        for stage, block in enumerate(model.mtp)
    ]
    streams = {}
    handles += [
        block.register_forward_hook(
            lambda module, inputs, output, layer=layer: streams.__setitem__(layer, output[0, -1]))
        for layer, block in enumerate(model.layers)
    ]

    next_ids, main_hidden = model(ids[:, :SMALL_PROMPT], 0)[0::2]
    hiddens = [main_hidden[0]]
    model.forward_spec(next_ids, main_hidden)
    steps = {"next": [], "drafts": [], "logits": [], "confidence": []}
    for position in range(SMALL_PROMPT, total):
        next_ids, _, main_hidden = model(ids[:, position : position + 1], position)
        hiddens.append(main_hidden[0])
        out_ids, logits, confidence = model.forward_spec(next_ids, main_hidden, position)
        steps["next"].append(next_ids.int())
        steps["drafts"].append(out_ids[0, 1:].int())
        steps["logits"].append(logits[0])
        steps["confidence"].append(confidence[0])
    for handle in handles:
        handle.remove()

    run = {"ids": ids[0].int(), "main_hidden": torch.cat(hiddens),
           "last_streams": torch.stack([streams[layer] for layer in range(args.n_layers)])}
    run.update({key: torch.cat(value) if key == "next" else torch.stack(value)
                for key, value in steps.items()})
    for stage, chosen in experts.items():
        run[f"stage{stage}.experts"] = torch.stack(chosen)
    keep = {key: value for key, value in checkpoint.items()
            if key.startswith("mtp.") or key in ("embed.weight", "head.weight")}
    return keep, run


def write(tensors: dict, path: pathlib.Path) -> None:
    tensors = {key: value.contiguous() for key, value in tensors.items()}
    save_file(tensors, path)
    size = sum(value.numel() * value.element_size() for value in tensors.values())
    print(f"{path.name}: {len(tensors)} tensors, {size / 1024:.0f} KiB")


# ----- Real layers ------------------------------------------------------------------------

REAL_OUT = ROOT / "tests" / "data" / "deepseek-v4-flash" / "layers.safetensors"
# One layer of each kind: window + hash, CSA + hash, HCA + scored, CSA + scored.
REAL_LAYERS = (0, 2, 3, 4)
# The prompt ends 2 tokens into a CSA chunk and 126 tokens into an HCA chunk. The decode
# steps then complete chunks of both kinds. Near the end, a token sees more than 512 CSA
# entries, so the indexer must choose.
REAL_PROMPT, REAL_STEPS = 2302, 8


def real_positions() -> torch.Tensor:
    """The positions whose results the fixture keeps: early ones, chunk edges, the end."""
    chosen = {0, 1, 2, 3, 4, 63, 127, 128, 129, 255, 256, 257, 511, 512, 1023, 1024, 1500,
              2047, 2048, 2051, 2052, 2100, 2200}
    chosen.update(range(REAL_PROMPT - 6, REAL_PROMPT + REAL_STEPS))
    return torch.tensor(sorted(chosen))


def real_tokens(checkpoint: pathlib.Path, total: int = REAL_PROMPT + REAL_STEPS) -> torch.Tensor:
    """BOS, then the tokens of docs/design.md, cut to `total` tokens."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    text = (ROOT / "docs" / "design.md").read_text()
    ids = [0] + tokenizer.encode(text, add_special_tokens=False).ids
    assert len(ids) >= total, f"docs/design.md gives only {len(ids)} tokens"
    return torch.tensor(ids[:total]).view(1, -1)


def read_tensor(checkpoint: pathlib.Path, key: str) -> torch.Tensor:
    """One tensor of the checkpoint, found through model.safetensors.index.json."""
    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def fill_block(block: torch.nn.Module, checkpoint: pathlib.Path, layer: int) -> None:
    """Loads the weights of Block(layer) from the checkpoint, converted as convert.py does."""
    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    with torch.no_grad():
        for name, parameter in block.named_parameters():
            key = f"layers.{layer}.{name}"
            shard = index[key]
            if shard not in files:
                files[shard] = safe_open(checkpoint / shard, framework="pt", device="cpu")
            tensor = files[shard].get_tensor(key)
            if name.endswith("wo_a.weight"):
                scale = files[shard].get_tensor(key.replace("weight", "scale")).float()
                tiles = tensor.float().unflatten(0, (-1, 128)).unflatten(-1, (-1, 128))
                tensor = (tiles * scale[:, None, :, None]).flatten(2, 3).flatten(0, 1)
            elif "experts." in name and "shared" not in name and name.endswith(".weight"):
                tensor = tensor.view(torch.float4_e2m1fn_x2)
            elif name.endswith("tid2eid"):
                tensor = tensor.int()
            elif tensor.dtype == torch.bfloat16:
                tensor = tensor.float()
            shapes = getattr(block, "weight_shapes", {})
            assert tensor.shape == shapes.get(name, parameter.shape), key
            parameter.data = tensor


def release_block(block: torch.nn.Module) -> None:
    """Frees the weights of a block. Its caches and compressor state stay."""
    if not hasattr(block, "weight_shapes"):
        block.weight_shapes = {name: p.shape for name, p in block.named_parameters()}
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.data = parameter.data.new_empty(0)


def load_block(reference, args, checkpoint: pathlib.Path, layer: int) -> torch.nn.Module:
    """Block(layer) with its weights from the checkpoint."""
    block = reference.Block(layer, args)
    fill_block(block, checkpoint, layer)
    return block


def real_inputs(reference, checkpoint: pathlib.Path):
    """The model arguments, the token IDs and the streams of the real-layer runs."""
    from safetensors import safe_open

    config = json.loads((checkpoint / "inference" / "config.json").read_text())
    total = REAL_PROMPT + REAL_STEPS
    args = reference.ModelArgs(**config, max_batch_size=1, max_seq_len=(total + 127) // 128 * 128)
    ids = real_tokens(checkpoint)
    with safe_open(checkpoint / "model-00001-of-00048.safetensors", framework="pt") as f:
        rows = f.get_slice("embed.weight")
        embed = torch.stack([rows[i : i + 1][0] for i in ids[0].tolist()]).float()
    streams = embed.view(1, total, 1, -1).repeat(1, 1, args.hc_mult, 1)
    return args, ids, streams


def run_real_layer(reference, args, checkpoint, layer, ids, streams) -> tuple[dict, dict]:
    """One layer over the prompt and the decode steps: the records and the cache entries."""
    total = ids.size(1)
    block = load_block(reference, args, checkpoint, layer)
    record, handles = capture_layers(block, real_positions())
    with torch.inference_mode():
        block(streams[:, :REAL_PROMPT], 0, ids[:, :REAL_PROMPT])
        for position in range(REAL_PROMPT, total):
            block(streams[:, position : position + 1], position, ids[:, position : position + 1])
    for handle in handles:
        handle.remove()
    record = {key: torch.cat(value) for key, value in record.items() if not key.endswith(".x")}
    return record, compressed_entries(block, total)


def real_layer_fixtures(reference: types.ModuleType, checkpoint: pathlib.Path) -> dict:
    """Each layer of REAL_LAYERS on the embeddings of real text, at real_positions()."""
    args, ids, streams = real_inputs(reference, checkpoint)
    out = {"ids": ids[0].int(), "positions": real_positions().int()}
    for layer in REAL_LAYERS:
        record, entries = run_real_layer(reference, args, checkpoint, layer, ids, streams)
        out.update(record)
        out.update(entries)
        print(f"layer {layer}: done")
    return out


def cosine_and_row_error(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    """The lowest cosine similarity of a row, and the largest difference relative to the
    largest value of its row, as the C++ gate measures them."""
    a = actual.flatten(1).double()
    e = expected.flatten(1).double()
    cosine = (a * e).sum(1) / (a.norm(dim=1) * e.norm(dim=1))
    error = (a - e).abs().amax(1) / (1 + e.abs().amax(1))
    return cosine.min().item(), error.max().item()


def real_layer_noise(reference: types.ModuleType, checkpoint: pathlib.Path) -> None:
    """How far the reference moves from itself when its input moves by float32 noise.

    The C++ port sums in other orders than torch, so its values differ from the
    reference's by float32 noise, about 1e-7. The FP8 and FP4 roundings of the model
    amplify such a difference when a value lands on the other side of a rounding edge.
    This runs each layer again with its input streams times (1 + 2^-23 n), with n from a
    normal distribution, and prints how far each output moves from the fixture.
    """
    from safetensors.torch import load_file

    fixture = load_file(REAL_OUT)
    args, ids, streams = real_inputs(reference, checkpoint)
    generator = torch.Generator().manual_seed(20261122)
    noisy = streams * (1 + 2.0**-23 * torch.randn(streams.shape, generator=generator))
    for layer in REAL_LAYERS:
        record, _ = run_real_layer(reference, args, checkpoint, layer, ids, noisy)
        for name in ("attn_out", "ffn_out", "out"):
            key = f"layer{layer}.{name}"
            cosine, error = cosine_and_row_error(record[key], fixture[key])
            print(f"layer {layer} {name}: lowest cosine 1 - {1 - cosine:.1e}, "
                  f"largest row error {error:.1e}")
        same = (record[f"layer{layer}.route_experts"] == fixture[f"layer{layer}.route_experts"])
        print(f"layer {layer}: {int((~same.all(1)).sum())} positions route to other experts")


MODEL_OUT = ROOT / "tests" / "data" / "deepseek-v4-flash" / "model.safetensors"
# The whole model: a prompt that covers two HCA chunks and the window, then 3 decode steps.
# The last step completes a CSA chunk.
MODEL_PROMPT, MODEL_STEPS = 301, 3


def run_real_model(reference, checkpoint: pathlib.Path, noise: bool = False) -> dict:
    """Transformer.forward of the reference over all layers, one layer's weights at a time.

    The prompt pass runs layer by layer. Each decode step then loads the weights of each
    layer again, while the blocks keep their caches. Records the logits of the last token
    of each pass, and the last token's streams after each layer. noise: the embeddings are
    multiplied by (1 + 2^-23 n), with n from a normal distribution.
    """
    config = json.loads((checkpoint / "inference" / "config.json").read_text())
    total = MODEL_PROMPT + MODEL_STEPS
    args = reference.ModelArgs(**config, max_batch_size=1, max_seq_len=(total + 127) // 128 * 128)
    ids = real_tokens(checkpoint, total)
    embed = read_tensor(checkpoint, "embed.weight")[ids[0]].float()
    if noise:
        generator = torch.Generator().manual_seed(20261122)
        embed = embed * (1 + 2.0**-23 * torch.randn(embed.shape, generator=generator))
    hc_fn = read_tensor(checkpoint, "hc_head_fn").float()
    hc_scale = read_tensor(checkpoint, "hc_head_scale").float()
    hc_base = read_tensor(checkpoint, "hc_head_base").float()
    norm = reference.RMSNorm(args.dim, args.norm_eps)
    norm.weight.data = read_tensor(checkpoint, "norm.weight").float()
    head = read_tensor(checkpoint, "head.weight").float()

    passes = [(0, MODEL_PROMPT)] + [(p, 1) for p in range(MODEL_PROMPT, total)]
    blocks = []
    for layer in range(args.n_layers):  # one layer's empty weights at a time
        blocks.append(reference.Block(layer, args))
        release_block(blocks[-1])
    logits, streams = [], []
    for start, count in passes:
        h = embed[start : start + count].view(1, count, 1, -1).repeat(1, 1, args.hc_mult, 1)
        after = []
        for layer, block in enumerate(blocks):
            fill_block(block, checkpoint, layer)
            with torch.inference_mode():
                h = block(h, start, ids[:, start : start + count])
            release_block(block)
            after.append(h[0, -1].clone())
        with torch.inference_mode():
            y = blocks[-1].hc_head(h[:, -1:], hc_fn, hc_scale, hc_base)
            logits.append(F.linear(norm(y)[0, -1].float(), head))
        streams.append(torch.stack(after))
        print(f"pass at {start}: top token {int(logits[-1].argmax())}", flush=True)
    return {"ids": ids[0].int(), "logits": torch.stack(logits), "streams": torch.stack(streams)}


def real_model_noise(reference, checkpoint: pathlib.Path) -> None:
    """How far the whole reference moves from the --model values under float32 noise."""
    from safetensors.torch import load_file

    fixture = load_file(MODEL_OUT)
    noisy = run_real_model(reference, checkpoint, noise=True)
    for i in range(fixture["logits"].size(0)):
        cosine, error = cosine_and_row_error(noisy["logits"][i : i + 1], fixture["logits"][i : i + 1])
        same = int(noisy["logits"][i].argmax()) == int(fixture["logits"][i].argmax())
        print(f"pass {i} logits: cosine 1 - {1 - cosine:.1e}, largest row error {error:.1e}, "
              f"same top token: {same}")
    for layer in range(fixture["streams"].size(1)):
        cosine, error = cosine_and_row_error(noisy["streams"][:, layer], fixture["streams"][:, layer])
        print(f"after layer {layer}: lowest cosine 1 - {1 - cosine:.1e}, row error {error:.1e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=pathlib.Path, default=CHECKPOINT)
    parser.add_argument("--real", action="store_true",
                        help=f"write the real-layer fixtures to {REAL_OUT.relative_to(ROOT)} "
                             "(about 7 GB of memory, a few minutes)")
    parser.add_argument("--model", action="store_true",
                        help=f"write the whole-model values to {MODEL_OUT.relative_to(ROOT)}")
    parser.add_argument("--dspark", action="store_true",
                        help="write only the DSpark fixtures (ADR-063)")
    parser.add_argument("--noise", action="store_true",
                        help="print how far the real layers (or with --model, the whole "
                             "model) move from their fixture when the input moves by "
                             "float32 noise")
    options = parser.parse_args()

    reference = load_reference(options.checkpoint)
    if options.model and options.noise:
        real_model_noise(reference, options.checkpoint)
        return
    if options.model:
        MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
        write(run_real_model(reference, options.checkpoint), MODEL_OUT)
        return
    if options.noise:
        real_layer_noise(reference, options.checkpoint)
        return
    if options.real:
        REAL_OUT.parent.mkdir(parents=True, exist_ok=True)
        write(real_layer_fixtures(reference, options.checkpoint), REAL_OUT)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    # The DSpark fixtures draw from their own generator, so the files before them stay the same.
    checkpoint, run = dspark_fixtures(reference, torch.Generator().manual_seed(20261125))
    write(checkpoint, OUT / "dspark_model.safetensors")
    write(run, OUT / "dspark_run.safetensors")
    if options.dspark:
        return
    args = json.loads((options.checkpoint / "inference" / "config.json").read_text())
    defaults = {"norm_eps": 1e-6, "hc_eps": 1e-6}
    args = {**defaults, **args}
    generator = torch.Generator().manual_seed(20261122)

    for name, tensors in (
        ("quant", quant_fixtures(reference, generator)),
        ("rope", rope_fixtures(reference, args, generator)),
        ("hc", hc_fixtures(reference, args, generator)),
        ("linear", linear_fixtures(reference, generator)),
        ("window", window_fixtures(reference, generator)),
    ):
        write(tensors, OUT / f"{name}.safetensors")
    checkpoint, run = small_model_fixtures(reference, generator)
    write(checkpoint, OUT / "small_model.safetensors")
    write(run, OUT / "small_run.safetensors")


if __name__ == "__main__":
    main()
