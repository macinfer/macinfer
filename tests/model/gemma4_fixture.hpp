// Reads the Gemma 4 reference values written by tools/fixtures/make_gemma4_fixtures.py into
// tests/fixtures/gemma4/, and loads the small fixture model for layer and full-model tests.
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
#include "model/gemma4/config.hpp"
#include "model/gemma4/weights.hpp"
#include "model/tensor_store.hpp"
#include "test_support.hpp"

namespace macinfer::test {

class Gemma4Fixture {
public:
    explicit Gemma4Fixture(const std::string& name) {
        auto file = SafetensorsFile::open(fixture("gemma4/" + name + ".safetensors"));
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
    const SafetensorsFile& file() const { return *file_; }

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

struct SmallGemma4 {
    gemma4::Gemma4Config config;
    std::optional<gemma4::ModelWeightStore> model;
    std::vector<gemma4::LayerWeightStore> layers;

    SmallGemma4() {
        auto cfg = gemma4::Gemma4Config::load(fixture("gemma4/small_config.json"));
        if (!cfg) {
            throw std::runtime_error(cfg.error().describe());
        }
        config = std::move(*cfg);
        Gemma4Fixture ckpt("small_model");
        const TensorLookup lookup = lookup_in(ckpt.file());
        auto m = gemma4::ModelWeightStore::load(lookup, config);
        if (!m) {
            throw std::runtime_error(m.error().describe());
        }
        model.emplace(std::move(*m));
        layers.reserve(static_cast<std::size_t>(config.num_layers));
        for (int i = 0; i < config.num_layers; ++i) {
            auto l = gemma4::LayerWeightStore::load(lookup, config, i);
            if (!l) {
                throw std::runtime_error(l.error().describe());
            }
            layers.push_back(std::move(*l));
        }
    }
};

} // namespace macinfer::test
