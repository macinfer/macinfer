# Third-party notices

MacInfer is licensed under the Apache License 2.0. The text is in [LICENSE](LICENSE). Some parts of this repository come from other projects or from model weights. This file names each source, its license and the parts of MacInfer that use it.

## Code that MacInfer ports

### Hugging Face transformers

- Source: the `inkling2_loop` model code of Hugging Face transformers v5.24.1. Copyright 2026 the HuggingFace Team.
- License: Apache License 2.0, the same text as [LICENSE](LICENSE).
- Use: `src/model/inkling2/` is a C++ port of that Python code. `tools/fixtures/make_inkling2_fixtures.py` runs it to write reference values.
- Changes: MacInfer wrote the port in C++, for the CPU and for Metal. No file of transformers is in this repository.

- Source: the `qwen4_moe` model code of Hugging Face transformers 5.26.0. Copyright 2026 The Qwen Team and The HuggingFace Inc. team.
- License: Apache License 2.0, the same text as [LICENSE](LICENSE).
- Use: `src/model/qwen4/` is a C++ port of that Python code. `tools/fixtures/make_qwen4_fixtures.py` runs it to write reference values into `tests/fixtures/qwen4/`, with random weights.
- Changes: MacInfer writes the port in C++, for the CPU and for Metal. No file of transformers is in this repository.

- Source: the `glm5_next` model code of Hugging Face transformers 5.26.0. Copyright 2026 Zhipu AI and The HuggingFace Inc. team.
- License: Apache License 2.0, the same text as [LICENSE](LICENSE).
- Use: `src/model/glm5_next/` is a C++ port of that Python code. `tools/fixtures/make_glm5_next_fixtures.py` runs it to write reference values into `tests/fixtures/glm5_next/`, with random weights.
- Changes: MacInfer writes the port in C++, for the CPU and for Metal. No file of transformers is in this repository.

- Source: the `gemma4` model code of Hugging Face transformers v5.24.1 (`models/gemma4/modeling_gemma4.py`) and `chat_template.jinja` from `google/gemma-4-26B-A4B-it` (commit `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`). Copyright 2026 Google LLC and The HuggingFace Inc. team.
- License: Apache License 2.0, the same text as [LICENSE](LICENSE).
- Use: `src/model/gemma4/` is a C++ port of the model code, `src/tokenizer/gemma4_chat.cpp` and `src/tokenizer/gemma4_parser.cpp` port the chat template and output format, and `tools/fixtures/make_gemma4_fixtures.py` writes random-weight reference values into `tests/fixtures/gemma4/`.
- Changes: MacInfer writes the port in C++, for the CPU and for Metal. No file of transformers is in this repository.

### GLM-5.3-Flash chat template

- Source: `chat_template.jinja` and `generation_config.json`, which come with the GLM-5.3-Flash release (`zai-org/GLM-5.3-Flash`, commit `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`). Copyright (c) 2026 Z.AI Co., Ltd.
- License: MIT License. Its text is at the end of this file.
- Use: `src/tokenizer/glm5_next_chat.cpp` and `src/tokenizer/glm5_next_parser.cpp` port the chat template, tool format, and output tags into C++.
- Changes: MacInfer writes the port in C++. No file of the release is in this repository.

### Qwen 4 chat encoding

- Source: `encoding_qwen4.py` and `tokenization_qwen4.py`, which come with the Qwen4-35B-A3B release (`Qwen/Qwen4-35B-A3B`). Copyright 2026 the Qwen Team, Alibaba Group.
- License: Apache License 2.0, the same text as [LICENSE](LICENSE).
- Use: `src/tokenizer/qwen4_chat.cpp` is a C++ port of the chat encoder. `tools/fixtures/make_qwen4_tokenizer_fixtures.py` runs the release's encoder and its BPE to write `tests/fixtures/qwen4/chat.json`: texts, conversations and their token IDs.
- Changes: MacInfer writes the port in C++. No file of the release is in this repository.

### DeepSeek-V4 reference code

- Source: `inference/model.py` and `inference/kernel.py`, which come with the DeepSeek-V4-Flash-0731 checkpoint. Copyright (c) 2023 DeepSeek.
- License: MIT License. Its text is at the end of this file.
- Use: `src/model/deepseek_v4/` is a C++ port of that code. `tools/fixtures/make_deepseek_v4_fixtures.py` runs it to write reference values. The script also holds PyTorch versions of the tilelang kernels in `kernel.py`.

### Mistral 5 NemoChonk reference code and Tekken v15 chat template

- Source: `mistral/Mistral5-NemoChonk-Preview` (model, GDP, Sparse MQA, indexer, wide residual, MXFP4 routed experts, and tool/reasoning parsers) and `mistralai/mistral-common` (`tekken.py` and `v15_chat.jinja`). Copyright 2026 Mistral AI and vLLM contributors.
- License: Apache License 2.0, the same text as [LICENSE](LICENSE).
- Use: `src/model/mistral5/` and `src/kernels/mistral5_*.h` port the text model into C++ and Metal 4, `src/tokenizer/bpe.cpp` implements Tekken v15 loading and merging, `src/tokenizer/mistral5_chat.cpp` and `src/tokenizer/mistral5_parser.cpp` port the v15 chat format and output parser, and `tools/fixtures/make_mistral5_fixtures.py` writes random-weight reference values into `tests/fixtures/mistral5/`.
- Changes: MacInfer writes the port in C++ and Metal. No file of either repository is in this repository.

### mini-infer

- Source: `tests/unit/models/deepseek_v4/_v4_reference_helpers.py` of mini-infer, a project of the same author. Copyright (c) 2026 Jonathan Berhe.
- License: MIT License.
- Use: the PyTorch kernel versions in `tools/fixtures/make_deepseek_v4_fixtures.py` come from it.

## Data from model weights

The files in `tests/data/` hold values that the models computed with their real weights: layer inputs and outputs, hidden states, logits, routed experts and their routing weights, token IDs of tokenizer cases, chat format cases and greedy outputs. They hold no model weights. The large `.safetensors` files are published as GitHub Release assets and downloaded with `tools/fetch_test_data.py`.

| Folder | Model | Provider | License |
| --- | --- | --- | --- |
| `tests/data/deepseek-v4-flash/` | DeepSeek-V4-Flash-0731 | DeepSeek | MIT License, Copyright (c) 2023 DeepSeek |
| `tests/data/gpt-oss-20b/` | gpt-oss-20b (`openai/gpt-oss-20b`) | OpenAI | Apache License 2.0 |
| `tests/data/inkling-2-mini/` | Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`) | Thinking Machines Lab, Inc. | Apache License 2.0. The use of the model also follows its [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/). |
| `tests/data/gemma4/` | Gemma 4 26B-A4B (`google/gemma-4-26B-A4B-it`) | Google LLC | Apache License 2.0 |

The small models in `tests/fixtures/` have random weights, with the tensor names of the real models.

## Build dependencies

When CMake configures a build, it downloads these projects (`cmake/dependencies.cmake`). They are not in this repository. A binary release of MacInfer must include the notices of the projects that it links.

| Project | Version | License | Use |
| --- | --- | --- | --- |
| metal-cpp | `release/metal-cpp_macOS27.0.1_iOS27.0.1` | Apache License 2.0 | the C++ interface to Metal |
| nlohmann/json | 3.12.0 | MIT License | JSON files |
| PCRE2 | 10.49 | BSD-3-Clause, with the PCRE2 exception | the pre-split of the tokenizers |
| cpp-httplib | 0.65.0 | MIT License | `macinfer serve` |
| GoogleTest | 1.18.0 | BSD-3-Clause | the tests only |

## Logo font

The MacInfer logo files in `site/brand/` and `site/favicon.svg` use the letter shapes of Varela Round, converted to SVG paths. The repository does not contain the font itself. Varela Round is copyright 2023 The Varela Round Project Authors (https://github.com/alefalefalef/Varela-Round-Hebrew/), with the Reserved Font Names "Varela" and "Varela Round". It is licensed under the SIL Open Font License, Version 1.1 (https://openfontlicense.org).

## MIT License of the DeepSeek code

```text
MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MIT License of the GLM-5.3-Flash chat template

```text
MIT License

Copyright (c) 2026 Z.AI Co., Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
