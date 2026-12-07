// Reads the GLM-5.3-Flash reference fixtures written by tools/fixtures/make_glm5_next_fixtures.py
// into tests/fixtures/glm5_next/, and loads the small model through the checkpoint loader.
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
#include "model/glm5_next/config.hpp"
#include "model/glm5_next/weights.hpp"
#include "test_support.hpp"

namespace macinfer::test {

class Glm5NextFixture {
public:
    explicit Glm5NextFixture(const std::string& name) {
        auto file = SafetensorsFile::open(fixture("glm5_next/" + name + ".safetensors"));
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

inline glm5_next::Glm5NextConfig small_glm5_next_config() {
    auto config = glm5_next::Glm5NextConfig::load(fixture("glm5_next/small_config.json"));
    if (!config) {
        throw std::runtime_error(config.error().describe());
    }
    return *config;
}

struct SmallGlm5Next {
    glm5_next::Glm5NextConfig config = small_glm5_next_config();
    Glm5NextFixture checkpoint{"small_model"};
    std::vector<glm5_next::LayerWeightStore> layers;
    std::optional<glm5_next::ModelWeightStore> model;

    SmallGlm5Next() {
        const auto lookup = lookup_in(checkpoint.file());
        for (int layer = 0; layer < config.num_layers; ++layer) {
            auto store = glm5_next::LayerWeightStore::load(lookup, config, layer);
            if (!store) {
                throw std::runtime_error(store.error().describe());
            }
            layers.push_back(std::move(*store));
        }
        auto weights = glm5_next::ModelWeightStore::load(lookup, config);
        if (!weights) {
            throw std::runtime_error(weights.error().describe());
        }
        model.emplace(std::move(*weights));
    }
};

} // namespace macinfer::test
