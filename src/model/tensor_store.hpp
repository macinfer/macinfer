// Finds and reads the tensors of a checkpoint for the CPU references of DeepSeek-V4 and
// Inkling 2 (design doc: Models and weight formats). The DeepSeek-V4 port wrote these parts
// first (ADR-045). Milestone 10 moved them here, so that both models share them.
//
// A TensorReader copies a tensor into TensorBuffers, or with FileMaps it returns a span into
// the mapped checkpoint file. Then the OS file cache reads the bytes from the SSD at the
// first product that needs them.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/file_io.hpp"
#include "core/safetensors.hpp"

namespace macinfer {

// Finds a tensor by its name, in a checkpoint folder or in one safetensors file.
using TensorLookup = std::function<std::optional<Checkpoint::Entry>(std::string_view name)>;
// The returned lookup keeps a reference: the checkpoint or file must outlive it.
TensorLookup lookup_in(const Checkpoint& checkpoint);
TensorLookup lookup_in(const SafetensorsFile& file);

// The checkpoint files mapped into memory, each file once.
class FileMaps {
public:
    // The bytes of a tensor in its mapped file. Maps the file at its first use.
    Result<std::span<const std::byte>> tensor_bytes(const Checkpoint::Entry& entry);
    // Returns the mapped byte span for a file already opened through tensor_bytes, or empty.
    std::span<const std::byte> mapped_bytes(const std::filesystem::path& path) const {
        const auto it = maps_.find(path);
        return it != maps_.end() ? it->second.bytes() : std::span<const std::byte>{};
    }
    std::size_t file_count() const { return maps_.size(); }

private:
    std::map<std::filesystem::path, MappedFile> maps_;
};

// The memory of loaded tensors. A move of the vectors keeps their heap buffers in place.
// So spans into them stay valid after a move of their store.
struct TensorBuffers {
    std::vector<std::vector<std::uint8_t>> bytes;
    std::vector<std::vector<float>> floats;
    std::vector<std::vector<std::int64_t>> ints;

    std::uint64_t size_bytes() const;
};

// Reads tensors into TensorBuffers. Each getter checks the dtype and the shape. After the
// first failure, the getters return empty values, and the reader keeps that first error.
// So a caller checks once at the end instead of after every tensor. A model's loader adds
// getters for its matrix formats.
class TensorReader {
public:
    // prefix goes before every name, for example "layers.3.".
    TensorReader(const TensorLookup& lookup, TensorBuffers& buffers, std::string prefix,
                 FileMaps* maps)
        : lookup_(lookup), buffers_(buffers), prefix_(std::move(prefix)), maps_(maps) {}

    // A tensor in its stored bytes: a span into its mapped file with FileMaps, else a copy.
    std::span<const std::uint8_t> bytes(const std::string& name, DType dtype,
                                        const std::vector<std::int64_t>& shape);
    // A BF16 or F32 tensor, as float32.
    std::span<const float> floats(const std::string& name, const std::vector<std::int64_t>& shape);
    std::span<const std::int64_t> ints(const std::string& name,
                                       const std::vector<std::int64_t>& shape);
    // Whether the checkpoint has the tensor, with any dtype and shape.
    bool has(const std::string& name) const { return lookup_(prefix_ + name).has_value(); }
    // The dtype of a tensor that the checkpoint has, else nullopt.
    std::optional<DType> dtype(const std::string& name) const;

    const std::optional<Error>& error() const { return error_; }

private:
    std::optional<Checkpoint::Entry> find(const std::string& name,
                                          std::initializer_list<DType> dtypes,
                                          const std::vector<std::int64_t>& shape);
    void read(const Checkpoint::Entry& entry, std::span<std::byte> out);

    const TensorLookup& lookup_;
    TensorBuffers& buffers_;
    std::string prefix_;
    FileMaps* maps_;
    std::optional<Error> error_;
};

} // namespace macinfer
