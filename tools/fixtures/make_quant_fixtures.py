"""Writes the reference values for tests/core/quant_test.cpp into tests/fixtures/quant/.

Run it from the repository root:

    uv run tools/fixtures/make_quant_fixtures.py

ml_dtypes decodes every FP8, E8M0 and FP4 code with no code from this project, so the
C++ decoders are checked against an independent implementation. The MXFP4 reference
follows transformers' convert_moe_packed_tensors (transformers/integrations/mxfp4.py),
rewritten in NumPy: low nibble first, then ldexp by (scale - 127).

The output files are small, and the repository keeps them.
"""

import json
import pathlib

import ml_dtypes
import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "quant"

# The same table as transformers.integrations.mxfp4.FP4_VALUES.
FP4_VALUES = np.array(
    [+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def decode_all_codes(dtype, count: int) -> np.ndarray:
    codes = np.arange(count, dtype=np.uint8)
    return codes.view(dtype).astype(np.float32)


def write_minifloat_tables() -> None:
    decode_all_codes(ml_dtypes.float8_e4m3fn, 256).tofile(OUT / "fp8_e4m3.f32")
    decode_all_codes(ml_dtypes.float8_e5m2, 256).tofile(OUT / "fp8_e5m2.f32")
    decode_all_codes(ml_dtypes.float8_e8m0fnu, 256).tofile(OUT / "e8m0.f32")
    fp4 = decode_all_codes(ml_dtypes.float4_e2m1fn, 16)
    # The transformers table and ml_dtypes must agree, sign of zero included.
    assert np.array_equal(fp4.view(np.uint32), FP4_VALUES.view(np.uint32)), fp4
    fp4.tofile(OUT / "fp4_e2m1.f32")


def write_mxfp4_case() -> None:
    rows, groups = 8, 4
    rng = np.random.default_rng(seed=0)
    blocks = rng.integers(0, 256, size=(rows, groups, 16), dtype=np.uint8)
    # Scales around 127 (a factor near 1), plus the extremes that still decode to a number.
    scales = rng.integers(110, 145, size=(rows, groups), dtype=np.uint8)
    scales[0, 0] = 0
    scales[1, 1] = 254

    out = np.empty((rows, groups, 32), dtype=np.float32)
    out[..., 0::2] = FP4_VALUES[blocks & 0x0F]
    out[..., 1::2] = FP4_VALUES[blocks >> 4]
    exponents = scales.astype(np.int32) - 127
    # Scale 254 times 6.0 is 6 * 2^127, above the float32 maximum, so it becomes
    # infinity. The C++ decoder must give infinity there too.
    with np.errstate(over="ignore"):
        out = np.ldexp(out, exponents[..., None]).astype(np.float32)

    blocks.tofile(OUT / "mxfp4_blocks.u8")
    scales.tofile(OUT / "mxfp4_scales.u8")
    out.tofile(OUT / "mxfp4_expected.f32")
    (OUT / "mxfp4_meta.json").write_text(json.dumps({"rows": rows, "groups": groups}) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_minifloat_tables()
    write_mxfp4_case()
    print(f"wrote quant fixtures to {OUT}")


if __name__ == "__main__":
    main()
