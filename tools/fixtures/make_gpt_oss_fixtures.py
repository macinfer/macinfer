"""Writes small gpt-oss reference values for tests/model/rope_test.cpp into tests/fixtures/gpt_oss/.

Run it from the repository root. It needs torch, from the "fixtures" dependency group, and
the gpt-oss-20b config.json in models/gpt-oss-20b/ (no weights):

    uv run --group fixtures tools/fixtures/make_gpt_oss_fixtures.py

transformers' own GptOssRotaryEmbedding computes every value, so the C++ code is checked
against the reference implementation, not against a copy of it:

    inv_freq            the 32 YaRN inverse frequencies of one head
    attention_scaling   the YaRN factor that multiplies cos and sin
    cos, sin            at a few positions, in float32 (transformers then casts them to the
                        model dtype; the engine keeps float32)
    rotated             one head vector after apply_rotary_pos_emb

The file holds the real config (truncate false) and a variant with truncate true, the value
that transformers uses when config.json has no "truncate".

The output file is small, and the repository keeps it.
"""

import copy
import json
import pathlib

import torch
from transformers import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import (
    GptOssRotaryEmbedding,
    _apply_rotary_emb,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "gpt_oss"
POSITIONS = [0, 1, 2, 127, 128, 4095, 4096, 10_000, 131_071]


def rope_values(config: GptOssConfig) -> dict:
    rope = GptOssRotaryEmbedding(config)
    positions = torch.tensor([POSITIONS], dtype=torch.long)
    # Only the dtype of x matters: float32 gives float32 cos and sin.
    x = torch.zeros(1, dtype=torch.float32)
    cos, sin = rope(x, positions)
    generator = torch.Generator().manual_seed(3)
    head = torch.randn(config.head_dim, generator=generator, dtype=torch.float32)
    rotated = _apply_rotary_emb(head, cos[0, -2], sin[0, -2])  # position 10,000
    return {
        "inv_freq": rope.inv_freq.tolist(),
        "attention_scaling": float(rope.attention_scaling),
        "positions": POSITIONS,
        "cos": cos[0].tolist(),
        "sin": sin[0].tolist(),
        "rotate_position": POSITIONS[-2],
        "head": head.tolist(),
        "rotated": rotated.tolist(),
    }


def main() -> None:
    config = GptOssConfig.from_pretrained(ROOT / "models" / "gpt-oss-20b")
    truncated = copy.deepcopy(config)
    truncated.rope_parameters["truncate"] = True
    OUT.mkdir(parents=True, exist_ok=True)
    data = {
        "transformers_note": "GptOssRotaryEmbedding on models/gpt-oss-20b/config.json",
        "truncate_false": rope_values(config),
        "truncate_true": rope_values(truncated),
    }
    with open(OUT / "rope.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {OUT / 'rope.json'}")


if __name__ == "__main__":
    main()
