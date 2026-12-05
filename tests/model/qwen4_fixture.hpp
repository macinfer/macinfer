// Reads the Qwen 4 reference values that tools/fixtures/make_qwen4_fixtures.py writes into
// tests/fixtures/qwen4/, and loads the script's small model with the checkpoint loader. The
// comparison helpers are the ones of the DeepSeek-V4 tests.
#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/weights.hpp"
#include "test_support.hpp"

namespace macinfer::test {

class Qwen4Fixture {
public:
    // name: the file name without ".safetensors", for example "small_run".
    explicit Qwen4Fixture(const std::string& name) {
        auto file = SafetensorsFile::open(fixture("qwen4/" + name + ".safetensors"));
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
    bool has(const std::string& name) const { return file_->find(name) != nullptr; }
    const SafetensorsFile& file() const { return *file_; }

private:
    template <class T> std::vector<T> read(const std::string& name, DType dtype) const {
        const TensorInfo* tensor = file_->find(name);
        if (tensor == nullptr) {
            throw std::runtime_error("the fixture has no tensor " + name);
        }
        if (tensor->dtype != dtype) {
            throw std::runtime_error("tensor " + name + " has another dtype");
        }
        auto bytes = file_->read_all(*tensor);
        if (!bytes) {
            throw std::runtime_error(bytes.error().describe());
        }
        std::vector<T> values(bytes->size() / sizeof(T));
        std::memcpy(values.data(), bytes->data(), bytes->size());
        return values;
    }

    std::optional<SafetensorsFile> file_;
};

// The configuration of the script's small model, from small_config.json.
inline qwen4::Qwen4Config small_qwen4_config() {
    auto config = qwen4::Qwen4Config::load(fixture("qwen4/small_config.json"));
    if (!config) {
        throw std::runtime_error(config.error().describe());
    }
    return *config;
}

// The small model's weights: every layer and the parts outside the layers.
struct SmallQwen4 {
    qwen4::Qwen4Config config = small_qwen4_config();
    Qwen4Fixture checkpoint{"small_model"};
    std::vector<qwen4::LayerWeightStore> layers;
    std::optional<qwen4::ModelWeightStore> model;

    SmallQwen4() {
        const auto lookup = lookup_in(checkpoint.file());
        for (int layer = 0; layer < config.num_layers; ++layer) {
            auto store = qwen4::LayerWeightStore::load(lookup, config, layer);
            if (!store) {
                throw std::runtime_error(store.error().describe());
            }
            layers.push_back(std::move(*store));
        }
        auto weights = qwen4::ModelWeightStore::load(lookup, config);
        if (!weights) {
            throw std::runtime_error(weights.error().describe());
        }
        model.emplace(std::move(*weights));
    }
};

} // namespace macinfer::test
