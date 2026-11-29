// Reads the DeepSeek-V4 reference values that tools/fixtures/make_deepseek_v4_fixtures.py
// writes into tests/fixtures/deepseek_v4/, and compares float results with them. Also
// gives the configuration of the script's small model.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "model/deepseek_v4/config.hpp"
#include "test_support.hpp"

namespace macinfer::test {

class V4Fixture {
public:
    // name: the file name without ".safetensors", for example "quant".
    explicit V4Fixture(const std::string& name) {
        auto file = SafetensorsFile::open(fixture("deepseek_v4/" + name + ".safetensors"));
        if (!file) {
            throw std::runtime_error(file.error().describe());
        }
        file_.emplace(std::move(*file));
    }

    std::vector<float> floats(const std::string& name) const {
        return read<float>(name, DType::F32);
    }
    std::vector<std::int32_t> ints(const std::string& name) const {
        return read<std::int32_t>(name, DType::I32);
    }
    std::vector<std::uint8_t> u8(const std::string& name) const {
        return read<std::uint8_t>(name, DType::U8);
    }
    // The stored bytes of a tensor of any dtype, for example a BF16 matrix for a GPU test.
    std::vector<std::uint8_t> raw(const std::string& name) const {
        auto bytes = file_->read_all(info(name));
        if (!bytes) {
            throw std::runtime_error(bytes.error().describe());
        }
        const auto* data = reinterpret_cast<const std::uint8_t*>(bytes->data());
        return {data, data + bytes->size()};
    }
    bool has(const std::string& name) const { return file_->find(name) != nullptr; }
    const SafetensorsFile& file() const { return *file_; }
    const std::vector<std::int64_t>& shape(const std::string& name) const {
        return info(name).shape;
    }

private:
    const TensorInfo& info(const std::string& name) const {
        const TensorInfo* found = file_->find(name);
        if (found == nullptr) {
            throw std::runtime_error("the fixture has no tensor " + name);
        }
        return *found;
    }

    template <class T> std::vector<T> read(const std::string& name, DType dtype) const {
        const TensorInfo& tensor = info(name);
        if (tensor.dtype != dtype) {
            throw std::runtime_error("tensor " + name + " has another dtype");
        }
        auto bytes = file_->read_all(tensor);
        if (!bytes) {
            throw std::runtime_error(bytes.error().describe());
        }
        std::vector<T> values(bytes->size() / sizeof(T));
        std::memcpy(values.data(), bytes->data(), bytes->size());
        return values;
    }

    std::optional<SafetensorsFile> file_;
};

// The configuration of SMALL_ARGS in the fixture script: 4 layers with the 4 layer kinds of
// V4-Flash (window + hash routing, CSA + hash, HCA + scored, CSA + scored).
inline deepseek_v4::DeepseekV4Config small_v4_config() {
    deepseek_v4::DeepseekV4Config config;
    config.hidden_size = 256;
    config.num_layers = 4;
    config.vocab_size = 512;
    config.num_heads = 4;
    config.head_dim = 128;
    config.rope_head_dim = 64;
    config.q_lora_rank = 128;
    config.o_groups = 2;
    config.o_lora_rank = 128;
    config.sliding_window = 8;
    config.compress_ratios = {0, 4, 8, 4};
    config.index_heads = 4;
    config.index_head_dim = 128;
    config.index_topk = 4;
    config.rope_theta = 10000.0f;
    config.compress_rope_theta = 160000.0f;
    config.rope_scaling = {.factor = 16.0f, .original_max_position = 32};
    config.rms_norm_eps = 1e-6f;
    config.hc_mult = 4;
    config.hc_sinkhorn_iters = 20;
    config.hc_eps = 1e-6f;
    config.num_experts = 8;
    config.num_shared_experts = 1;
    config.experts_per_token = 2;
    config.moe_intermediate_size = 128;
    config.num_hash_layers = 2;
    config.score_function = deepseek_v4::ScoreFunction::SqrtSoftplus;
    config.routed_scaling_factor = 1.5f;
    config.swiglu_limit = 10.0f;
    return config;
}

// The largest |actual - expected| / (1 + |expected|).
inline float max_relative_error(std::span<const float> actual, std::span<const float> expected) {
    float worst = 0.0f;
    for (std::size_t i = 0; i < actual.size() && i < expected.size(); ++i) {
        worst =
            std::max(worst, std::fabs(actual[i] - expected[i]) / (1.0f + std::fabs(expected[i])));
    }
    return worst;
}

// Expects |actual - expected| <= tolerance * (1 + |expected|) for every value.
inline void expect_close(std::span<const float> actual, std::span<const float> expected,
                         float tolerance, const std::string& what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    std::size_t worst = 0;
    float worst_error = 0.0f;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float error = std::fabs(actual[i] - expected[i]) / (1.0f + std::fabs(expected[i]));
        if (!(error <= worst_error)) {
            worst_error = error;
            worst = i;
        }
    }
    EXPECT_LE(worst_error, tolerance) << what << ": value " << worst << " is " << actual[worst]
                                      << ", the reference has " << expected[worst];
}

// The largest |actual - expected| / (1 + max |expected| of its row), for rows of `row`
// values. float32 noise in a sum follows its largest terms. In a token's hidden state, a
// small value next to large ones carries the noise of the large ones.
inline float max_row_error(std::span<const float> actual, std::span<const float> expected,
                           std::size_t row) {
    float worst = 0.0f;
    for (std::size_t begin = 0; begin + row <= expected.size(); begin += row) {
        float scale = 0.0f;
        for (std::size_t i = begin; i < begin + row; ++i) {
            scale = std::max(scale, std::fabs(expected[i]));
        }
        for (std::size_t i = begin; i < begin + row && i < actual.size(); ++i) {
            worst = std::max(worst, std::fabs(actual[i] - expected[i]) / (1.0f + scale));
        }
    }
    return worst;
}

// Expects max_row_error <= tolerance.
inline void expect_close_rows(std::span<const float> actual, std::span<const float> expected,
                              std::size_t row, float tolerance, const std::string& what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    EXPECT_LE(max_row_error(actual, expected, row), tolerance) << what;
}

} // namespace macinfer::test
