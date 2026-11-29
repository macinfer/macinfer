// Reader and writer for the safetensors format (design doc: Models and weight formats).
//
// A safetensors file has three parts:
//   1. 8 bytes: N, the header length, as a little-endian unsigned integer.
//   2. N bytes: a JSON object. Each key is a tensor name, and each value gives its
//      dtype, its shape and its [begin, end) byte range relative to the data part.
//      An optional "__metadata__" key holds string pairs.
//   3. The data part: the raw tensor bytes, with no gaps between tensors.
//
// The reader only parses the header. Tensor bytes stay on disk until a caller asks
// for them, so opening a 13 GB checkpoint costs a few small reads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/error.hpp"
#include "core/file_io.hpp"
#include "core/tensor_view.hpp"

namespace macinfer {

struct TensorInfo {
    std::string name;
    DType dtype = DType::U8;
    std::vector<std::int64_t> shape;
    std::uint64_t offset = 0; // absolute byte offset in the file
    std::uint64_t size = 0;   // number of bytes
};

using Metadata = std::map<std::string, std::string>;

// The parsed header of one safetensors file.
struct SafetensorsHeader {
    std::vector<TensorInfo> tensors; // sorted by offset
    Metadata metadata;
    std::uint64_t data_start = 0; // 8 + header length
};

// Parses the JSON header. data_start is 8 + header length, and file_size is the size
// of the whole file. It checks every rule of the format: known dtypes, byte counts
// that match the shapes, and data ranges that cover the data part with no gap and
// no overlap. Exposed for tests, which feed it headers with no data behind them.
Result<SafetensorsHeader> parse_safetensors_header(std::string_view json, std::uint64_t data_start,
                                                   std::uint64_t file_size);

class SafetensorsFile {
public:
    static Result<SafetensorsFile> open(const std::filesystem::path& path);

    const TensorInfo* find(std::string_view name) const;
    std::span<const TensorInfo> tensors() const { return header_.tensors; }
    const Metadata& metadata() const { return header_.metadata; }
    std::uint64_t data_start() const { return header_.data_start; }
    const File& file() const { return file_; }
    const std::filesystem::path& path() const { return file_.path(); }

    // Reads part of a tensor: bytes [offset, offset + out.size()) of its data.
    Status read(const TensorInfo& tensor, std::uint64_t offset, std::span<std::byte> out) const;
    // Reads a whole tensor into a new vector. Meant for small tensors.
    Result<std::vector<std::byte>> read_all(const TensorInfo& tensor) const;

private:
    SafetensorsFile(File file, SafetensorsHeader header);

    File file_;
    SafetensorsHeader header_;
    std::unordered_map<std::string, std::size_t> index_; // name to position in tensors
};

// A model folder with one or more safetensors files.
class Checkpoint {
public:
    // Opens every file that model.safetensors.index.json lists. Without an index, it
    // opens every *.safetensors file in the folder.
    static Result<Checkpoint> open(const std::filesystem::path& dir);

    struct Entry {
        const SafetensorsFile* file = nullptr;
        const TensorInfo* tensor = nullptr;
    };

    std::optional<Entry> find(std::string_view name) const;
    // All tensors, sorted by name.
    std::vector<Entry> entries() const;
    std::size_t tensor_count() const { return index_.size(); }
    const std::filesystem::path& dir() const { return dir_; }

private:
    std::filesystem::path dir_;
    // unique_ptr keeps each file at a fixed address, so Entry pointers stay valid
    // when the Checkpoint moves.
    std::vector<std::unique_ptr<SafetensorsFile>> files_;
    std::map<std::string, Entry, std::less<>> index_;
};

// One tensor to write. The read callback fills out with the tensor bytes that start
// at offset, so a large tensor can stream from another file in chunks.
struct TensorSource {
    std::string name;
    DType dtype = DType::U8;
    std::vector<std::int64_t> shape;
    std::function<Status(std::uint64_t offset, std::span<std::byte> out)> read;
};

// A source over bytes in memory. The caller keeps the bytes alive until the write ends.
TensorSource tensor_from_bytes(std::string name, DType dtype, std::vector<std::int64_t> shape,
                               std::span<const std::byte> bytes);

// A source that copies a tensor from an open safetensors file.
TensorSource tensor_from_file(std::string name, const SafetensorsFile& file,
                              const TensorInfo& tensor);

// Writes a safetensors file with the tensors in the given order. It writes to
// "<path>.tmp" first and renames at the end.
Status write_safetensors(const std::filesystem::path& path, std::span<const TensorSource> tensors,
                         const Metadata& metadata = {});

} // namespace macinfer
