// Reads the Inkling-2-Mini reference values that tools/fixtures/make_inkling2_fixtures.py
// writes into tests/fixtures/inkling2/, and gives the configuration of the script's small
// model. The comparison helpers are the ones of the DeepSeek-V4 tests.
#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "model/inkling2/config.hpp"
#include "test_support.hpp"

namespace macinfer::test {

class Inkling2Fixture {
public:
    // name: the file name without ".safetensors", for example "quant".
    explicit Inkling2Fixture(const std::string& name) {
        auto file = SafetensorsFile::open(fixture("inkling2/" + name + ".safetensors"));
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
    // The stored bytes of a tensor of any dtype.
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

// The configuration of the script's small model, from small_config.json.
inline inkling2::Inkling2Config small_inkling2_config() {
    auto config = inkling2::Inkling2Config::load(fixture("inkling2/small_config.json"));
    if (!config) {
        throw std::runtime_error(config.error().describe());
    }
    return *config;
}

} // namespace macinfer::test
