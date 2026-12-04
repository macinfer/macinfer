# Tests

All C++ tests build into one program, `macinfer_tests`. Run them from the repository root with `ctest --preset debug`. Each folder under `tests/` tests the matching source folder under `src/`.

## Reference data

Small synthetic fixtures (tiny random-weight test files) in `tests/fixtures/` and small JSONL (JSON Lines) files in `tests/data/` stay directly in git, so unit and synthetic-model tests run immediately after you clone the repository.

Large real-model `.safetensors` reference files in `tests/data/` (`layers.safetensors` and `model.safetensors`, about 210 MiB total) are optional. If a reference file or local model checkpoint is absent, tests that depend on it skip automatically and report what is absent.

You can get the optional `.safetensors` reference files for real models in two ways:

1. Download the published assets from the GitHub Release and compare their SHA-256 hashes:

```bash
python3 tools/fetch_test_data.py
```

2. Generate any file locally from a downloaded model checkpoint with the script in the table below. For `macinfer-golden`, build the `release` preset first (`cmake --preset release` and `cmake --build --preset release`).

| Data | Location | How to make it |
| --- | --- | --- |
| FP8, E8M0, FP4, and MXFP4 values | `tests/fixtures/quant/` | `uv run tools/fixtures/make_quant_fixtures.py` |
| gpt-oss-20b 10,000 tokenizer cases and 7 chat cases | `tests/data/gpt-oss-20b/` | `uv run tools/fixtures/make_tokenizer_fixtures.py` (needs `tokenizer.json` and `chat_template.jinja` in `models/gpt-oss-20b/`) |
| gpt-oss-20b real layers 0 and 1, and full model from `transformers` (ADR-005, ADR-014) | `tests/data/gpt-oss-20b/layers.safetensors` and `model.safetensors` | `uv run --group fixtures tools/fixtures/make_gpt_oss_layer_fixtures.py` (add `--all` for `model.safetensors`) |
| gpt-oss-20b greedy gate: 10 prompts and first 64 greedy tokens each (ADR-033) | `tests/data/gpt-oss-20b/greedy_prompts.jsonl` and `greedy_golden.jsonl` | `build/release/tools/golden/macinfer-golden models/gpt-oss-20b --prompts tests/data/gpt-oss-20b/greedy_prompts.jsonl --out tests/data/gpt-oss-20b/greedy_golden.jsonl` |
| DeepSeek-V4 10,000 tokenizer cases, 18 chat cases, and 15 parse cases (ADR-055, ADR-060) | `tests/data/deepseek-v4-flash/tokenizer_cases.jsonl`, `chat_cases.jsonl`, `parse_cases.jsonl` | `uv run tools/fixtures/make_deepseek_tokenizer_fixtures.py` (needs `tokenizer.json` and `encoding/` in `models/deepseek-v4-flash-0731/`) |
| DeepSeek-V4 synthetic primitives, 4-layer model, and DSpark drafter (ADR-042, ADR-043, ADR-063) | `tests/fixtures/deepseek_v4/` | `uv run --group fixtures tools/fixtures/make_deepseek_v4_fixtures.py` |
| DeepSeek-V4-Flash real layers 0, 2, 3, and 4, and full model (ADR-044, ADR-045) | `tests/data/deepseek-v4-flash/layers.safetensors` and `model.safetensors` | Same script with `--real` and `--model` (needs `models/deepseek-v4-flash-0731/`) |
| Inkling-2-Mini 10,000 tokenizer cases and 28 chat cases (ADR-070, ADR-077) | `tests/data/inkling-2-mini/tokenizer_cases.jsonl` and `chat_cases.jsonl` | `uv run --group fixtures tools/fixtures/make_inkling2_tokenizer_fixtures.py` (needs tokenizer files in `models/inkling-2-mini/`) |
| Inkling-2-Mini synthetic quant and 8-layer loop model (ADR-066, ADR-067) | `tests/fixtures/inkling2/` | `uv run --group fixtures tools/fixtures/make_inkling2_fixtures.py` |
| Inkling-2-Mini real layers 1, 5, 7, 11, 20, and 23 (ADR-067) | `tests/data/inkling-2-mini/layers.safetensors` | Same script with `--real` (needs `models/inkling-2-mini/`) |

## Test levels

Each folder under `tests/` covers one subsystem and compares MacInfer outputs against an independent reference. On CI machines without a Metal 4 GPU, `python3 tools/run_host_tests.py --preset debug` runs all host and CPU suites. On an Apple silicon Mac with Metal 4, `ctest --preset debug` runs the full suite.

| Folder | What it tests | Reference |
| --- | --- | --- |
| `core/` | File I/O, safetensors, quantization decoders, chip specs, memory stats | `ml_dtypes`, NumPy, and compiler `_Float16` |
| `cpu/` | NEON and Accelerate reference math | Float32 reference equations |
| `metal/` | Metal 4 device, residency sets, timeline queue, timestamps, pipeline cache | CPU-computed values on real Apple silicon GPU |
| `kernels/` | Metal Shading Language kernels | CPU reference in `src/cpu/` and `src/model/` |
| `tokenizer/` | Pre-split, BPE, UTF-8 streaming, chat formats, reasoning and tool parsers | Hugging Face `tokenizers`, `transformers`, and DeepSeek `encoding_dsv4.py` |
| `experts/` | Repack, SSD reader, cache policy, slot pool, prefetch, memory watch | Resident expert execution and trace replay |
| `model/` | Model configuration, weights, RoPE (rotary position embeddings), KV cache (attention keys and values), and CPU and GPU runners for all three families | `transformers` and DeepSeek `inference/model.py` |
| `sampler/` | Greedy, temperature, and top-p sampling | Statistical and deterministic invariants |
| `generate/` | Token loop, sessions, multi-turn state, prefix checkpoints, SSD state slots | Scripted model and greedy gate |
| `server/` | Anthropic Messages API, OpenAI Chat Completions API, Server-Sent Events streams, control API, model catalog | Unit and loopback HTTP tests |
| `profile/` | Profile row serialization and report calculations | Known bandwidth and timing formulas |
| `cli/` and `tools/` | `macinfer models` and `macinfer-repack` subprocess behavior | Temporary synthetic model folders |
| `end_to_end/` | Full-model greedy generation (always picking the highest-scoring token) and chat flows | Reference golden outputs (stored expected tokens) |
