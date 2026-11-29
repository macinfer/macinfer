// A small gpt-oss checkpoint with the real tensor names and layout, for tests that need a
// model folder but not the 13 GB weights. Every tensor gets its own byte pattern, so a
// test can tell if bytes land in the wrong place.
#pragma once

#include <bit>
#include <cstdint>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "core/safetensors.hpp"

namespace macinfer::test {

struct SyntheticGptOss {
    int layers = 2;
    int experts = 4;
    int hidden = 64;
    int intermediate = 64;
    int heads = 4;
    int kv_heads = 2;
    int head_dim = 16;
    int vocab = 64;
    // false: every byte is pattern_byte(), for byte-for-byte tests of the repack. true:
    // small random numbers, so that a forward pass gives finite values: BF16 weights near
    // 0 (norm weights near 1), random FP4 codes and E8M0 scales from 2^-7 to 2^-1.
    bool numeric = false;
};

// A tensor's bytes in numeric mode, decided by its dtype and name.
inline void fill_numeric(const std::string& name, DType dtype, std::vector<std::byte>& data) {
    std::mt19937_64 rng(std::hash<std::string>{}(name)); // NOLINT(bugprone-random-generator-seed)
    if (dtype == DType::BF16) {
        const bool norm = name.ends_with("layernorm.weight") || name == "model.norm.weight";
        std::normal_distribution<float> value(norm ? 1.0f : 0.0f, norm ? 0.1f : 0.05f);
        for (std::size_t k = 0; k + 1 < data.size(); k += 2) {
            const auto bits = std::bit_cast<std::uint32_t>(value(rng)) >> 16;
            data[k] = static_cast<std::byte>(bits & 0xFF);
            data[k + 1] = static_cast<std::byte>(bits >> 8);
        }
        return;
    }
    const bool scales = name.ends_with("_scales");
    std::uniform_int_distribution<int> byte(scales ? 120 : 0, scales ? 126 : 255);
    for (auto& b : data) {
        b = static_cast<std::byte>(byte(rng));
    }
}

// Stops the test with the error, so a failed write never leaves half a model behind.
inline void check(const Status& status) {
    if (!status) {
        throw std::runtime_error(status.error().describe()); // gtest reports it as a failure
    }
}

// The byte at position i of the tensor with this name.
inline std::byte pattern_byte(const std::string& name, std::size_t i) {
    const auto seed = std::hash<std::string>{}(name);
    return static_cast<std::byte>((seed + i * 131 + (i >> 8) * 7) & 0xFF);
}

// Writes config.json, two safetensors files and model.safetensors.index.json into dir.
inline void write_synthetic_gpt_oss(const std::filesystem::path& dir,
                                    const SyntheticGptOss& m = {}) {
    struct Spec {
        std::string name;
        DType dtype;
        std::vector<std::int64_t> shape;
    };
    std::vector<Spec> layer_specs;
    const std::int64_t e = m.experts;
    const std::int64_t h = m.hidden;
    const std::int64_t i2 = 2 * static_cast<std::int64_t>(m.intermediate);
    for (int l = 0; l < m.layers; ++l) {
        auto name = [l](const char* suffix) {
            return std::format("model.layers.{}.{}", l, suffix);
        };
        const std::int64_t q = static_cast<std::int64_t>(m.heads) * m.head_dim;
        const std::int64_t kv = static_cast<std::int64_t>(m.kv_heads) * m.head_dim;
        layer_specs.push_back({name("input_layernorm.weight"), DType::BF16, {h}});
        layer_specs.push_back({name("post_attention_layernorm.weight"), DType::BF16, {h}});
        layer_specs.push_back({name("self_attn.q_proj.weight"), DType::BF16, {q, h}});
        layer_specs.push_back({name("self_attn.q_proj.bias"), DType::BF16, {q}});
        layer_specs.push_back({name("self_attn.k_proj.weight"), DType::BF16, {kv, h}});
        layer_specs.push_back({name("self_attn.k_proj.bias"), DType::BF16, {kv}});
        layer_specs.push_back({name("self_attn.v_proj.weight"), DType::BF16, {kv, h}});
        layer_specs.push_back({name("self_attn.v_proj.bias"), DType::BF16, {kv}});
        layer_specs.push_back({name("self_attn.o_proj.weight"), DType::BF16, {h, q}});
        layer_specs.push_back({name("self_attn.o_proj.bias"), DType::BF16, {h}});
        layer_specs.push_back({name("self_attn.sinks"), DType::BF16, {m.heads}});
        layer_specs.push_back({name("mlp.router.weight"), DType::BF16, {e, h}});
        layer_specs.push_back({name("mlp.router.bias"), DType::BF16, {e}});
        layer_specs.push_back(
            {name("mlp.experts.gate_up_proj_blocks"), DType::U8, {e, i2, h / 32, 16}});
        layer_specs.push_back(
            {name("mlp.experts.gate_up_proj_scales"), DType::U8, {e, i2, h / 32}});
        layer_specs.push_back({name("mlp.experts.gate_up_proj_bias"), DType::BF16, {e, i2}});
        layer_specs.push_back(
            {name("mlp.experts.down_proj_blocks"), DType::U8, {e, h, m.intermediate / 32, 16}});
        layer_specs.push_back(
            {name("mlp.experts.down_proj_scales"), DType::U8, {e, h, m.intermediate / 32}});
        layer_specs.push_back({name("mlp.experts.down_proj_bias"), DType::BF16, {e, h}});
    }
    const std::vector<Spec> top_specs{
        {"model.embed_tokens.weight", DType::BF16, {m.vocab, h}},
        {"lm_head.weight", DType::BF16, {m.vocab, h}},
        {"model.norm.weight", DType::BF16, {h}},
    };

    nlohmann::json index;
    auto write_file = [&](const std::string& file_name, const std::vector<Spec>& specs) {
        std::vector<std::vector<std::byte>> storage;
        std::vector<TensorSource> sources;
        for (const auto& spec : specs) {
            const auto bytes = *tensor_bytes(spec.dtype, spec.shape);
            auto& data = storage.emplace_back(bytes);
            if (m.numeric) {
                fill_numeric(spec.name, spec.dtype, data);
            } else {
                for (std::size_t k = 0; k < data.size(); ++k) {
                    data[k] = pattern_byte(spec.name, k);
                }
            }
            sources.push_back(tensor_from_bytes(spec.name, spec.dtype, spec.shape, data));
            index["weight_map"][spec.name] = file_name;
        }
        auto written = write_safetensors(dir / file_name, sources);
        if (!written) {
            throw std::runtime_error(written.error().describe());
        }
    };
    std::filesystem::create_directories(dir);
    write_file("model-00000-of-00002.safetensors", layer_specs);
    write_file("model-00001-of-00002.safetensors", top_specs);
    check(write_text_file(dir / "model.safetensors.index.json", index.dump()));

    nlohmann::json config;
    config["model_type"] = "gpt_oss";
    config["hidden_size"] = m.hidden;
    config["num_hidden_layers"] = m.layers;
    config["num_attention_heads"] = m.heads;
    config["num_key_value_heads"] = m.kv_heads;
    config["head_dim"] = m.head_dim;
    config["num_local_experts"] = m.experts;
    config["num_experts_per_tok"] = 2;
    config["intermediate_size"] = m.intermediate;
    config["vocab_size"] = m.vocab;
    config["sliding_window"] = 8;
    config["max_position_embeddings"] = 1024;
    config["eos_token_id"] = 1;
    config["pad_token_id"] = 0;
    config["rms_norm_eps"] = 1e-5;
    config["rope_theta"] = 150000;
    config["swiglu_limit"] = 7.0;
    config["rope_scaling"] = {{"rope_type", "yarn"},
                              {"factor", 32.0},
                              {"beta_fast", 32.0},
                              {"beta_slow", 1.0},
                              {"original_max_position_embeddings", 4096}};
    config["layer_types"] = nlohmann::json::array();
    for (int l = 0; l < m.layers; ++l) {
        config["layer_types"].push_back(l % 2 == 0 ? "sliding_attention" : "full_attention");
    }
    config["quantization_config"] = {{"quant_method", "mxfp4"}};
    check(write_text_file(dir / "config.json", config.dump(2)));
}

} // namespace macinfer::test
