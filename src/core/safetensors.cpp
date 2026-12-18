#include "core/safetensors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <nlohmann/json.hpp>

namespace macinfer {
namespace {

// The safetensors library refuses headers above 100 MB. Real headers are a few KB.
constexpr std::uint64_t kMaxHeaderBytes = 100ull * 1024 * 1024;

// The writer pads the header with spaces to a multiple of 8 bytes, as the Python
// library does, so that the data part starts at an aligned offset.
constexpr std::uint64_t kHeaderAlignment = 8;

// Chunk size for streaming copies in the writer.
constexpr std::size_t kCopyChunkBytes = std::size_t{16} * 1024 * 1024;

Result<TensorInfo> parse_tensor_entry(const std::string& name, const nlohmann::json& value) {
    if (!value.is_object()) {
        return fail(ErrorCode::Format, "tensor {}: entry is not an object", name);
    }
    const auto dtype_it = value.find("dtype");
    const auto shape_it = value.find("shape");
    const auto offsets_it = value.find("data_offsets");
    if (dtype_it == value.end() || shape_it == value.end() || offsets_it == value.end()) {
        return fail(ErrorCode::Format, "tensor {}: needs dtype, shape and data_offsets", name);
    }
    if (!dtype_it->is_string()) {
        return fail(ErrorCode::Format, "tensor {}: dtype is not a string", name);
    }
    const auto dtype = dtype_from_name(dtype_it->get<std::string>());
    if (!dtype) {
        return fail(ErrorCode::Unsupported, "tensor {}: unknown dtype {}", name,
                    dtype_it->get<std::string>());
    }

    TensorInfo info;
    info.name = name;
    info.dtype = *dtype;
    if (!shape_it->is_array()) {
        return fail(ErrorCode::Format, "tensor {}: shape is not an array", name);
    }
    for (const auto& dim : *shape_it) {
        if (!dim.is_number_unsigned()) {
            return fail(ErrorCode::Format,
                        "tensor {}: shape holds a value that is not a "
                        "non-negative integer",
                        name);
        }
        info.shape.push_back(static_cast<std::int64_t>(dim.get<std::uint64_t>()));
    }

    if (!offsets_it->is_array() || offsets_it->size() != 2 ||
        !(*offsets_it)[0].is_number_unsigned() || !(*offsets_it)[1].is_number_unsigned()) {
        return fail(ErrorCode::Format, "tensor {}: data_offsets must be two integers", name);
    }
    const auto begin = (*offsets_it)[0].get<std::uint64_t>();
    const auto end = (*offsets_it)[1].get<std::uint64_t>();
    if (end < begin) {
        return fail(ErrorCode::Format, "tensor {}: data_offsets end {} is before begin {}", name,
                    end, begin);
    }

    auto expected = tensor_bytes(info.dtype, info.shape);
    if (!expected) {
        return forward_error(expected, "tensor " + name);
    }
    if (*expected != end - begin) {
        return fail(ErrorCode::Format, "tensor {}: shape and dtype give {} bytes, offsets give {}",
                    name, *expected, end - begin);
    }
    // Relative for now. parse_safetensors_header adds data_start.
    info.offset = begin;
    info.size = end - begin;
    return info;
}

} // namespace

Result<SafetensorsHeader> parse_safetensors_header(std::string_view json, std::uint64_t data_start,
                                                   std::uint64_t file_size) {
    if (data_start > file_size) {
        return fail(ErrorCode::Format, "header ends at byte {}, after the end of the file ({})",
                    data_start, file_size);
    }
    // allow_exceptions = false: invalid JSON gives a "discarded" value, not an exception.
    const auto root = nlohmann::json::parse(json, nullptr, false);
    if (root.is_discarded()) {
        return fail(ErrorCode::Format, "header is not valid JSON");
    }
    if (!root.is_object()) {
        return fail(ErrorCode::Format, "header is not a JSON object");
    }

    SafetensorsHeader header;
    header.data_start = data_start;
    for (const auto& [key, value] : root.items()) {
        if (key == "__metadata__") {
            if (!value.is_object()) {
                return fail(ErrorCode::Format, "__metadata__ is not an object");
            }
            for (const auto& [meta_key, meta_value] : value.items()) {
                if (!meta_value.is_string()) {
                    return fail(ErrorCode::Format, "__metadata__ value for {} is not a string",
                                meta_key);
                }
                header.metadata[meta_key] = meta_value.get<std::string>();
            }
            continue;
        }
        auto tensor = parse_tensor_entry(key, value);
        if (!tensor) {
            return forward_error(tensor);
        }
        header.tensors.push_back(std::move(*tensor));
    }

    // The data part must be covered exactly: sorted by offset, each tensor starts where
    // the previous one ends, and the last one ends at the end of the file.
    std::ranges::sort(header.tensors, [](const TensorInfo& a, const TensorInfo& b) {
        return a.offset != b.offset ? a.offset < b.offset : a.size < b.size;
    });
    std::uint64_t expected_offset = 0;
    for (auto& tensor : header.tensors) {
        if (tensor.offset != expected_offset) {
            const auto* problem = tensor.offset < expected_offset ? "overlaps" : "leaves a gap";
            return fail(ErrorCode::Format, "tensor {} at data offset {} {} (expected {})",
                        tensor.name, tensor.offset, problem, expected_offset);
        }
        expected_offset += tensor.size;
        tensor.offset += data_start;
    }
    if (data_start + expected_offset != file_size) {
        return fail(ErrorCode::Format, "tensors end at byte {}, but the file has {} bytes",
                    data_start + expected_offset, file_size);
    }
    return header;
}

SafetensorsFile::SafetensorsFile(File file, SafetensorsHeader header)
    : file_(std::move(file)), header_(std::move(header)) {
    for (std::size_t i = 0; i < header_.tensors.size(); ++i) {
        index_.emplace(header_.tensors[i].name, i);
    }
}

Result<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path) {
    auto file = File::open_read(path);
    if (!file) {
        return forward_error(file);
    }
    auto file_size = file->size();
    if (!file_size) {
        return forward_error(file_size);
    }
    if (*file_size < 8) {
        return fail(ErrorCode::Format, "{}: {} bytes is too small for a safetensors file",
                    path.string(), *file_size);
    }

    std::array<std::byte, 8> length_bytes{};
    if (auto read = file->read_exact(0, length_bytes); !read) {
        return forward_error(read);
    }
    static_assert(std::endian::native == std::endian::little,
                  "the header length is little-endian, and so is Apple silicon");
    const auto header_length = std::bit_cast<std::uint64_t>(length_bytes);
    if (header_length > kMaxHeaderBytes || 8 + header_length > *file_size) {
        return fail(ErrorCode::Format, "{}: header length {} does not fit the file", path.string(),
                    header_length);
    }

    std::string json(header_length, '\0');
    if (auto read = file->read_exact(8, std::as_writable_bytes(std::span(json))); !read) {
        return forward_error(read);
    }
    auto header = parse_safetensors_header(json, 8 + header_length, *file_size);
    if (!header) {
        return forward_error(header, path.string());
    }
    return SafetensorsFile(std::move(*file), std::move(*header));
}

const TensorInfo* SafetensorsFile::find(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &header_.tensors[it->second];
}

Status SafetensorsFile::read(const TensorInfo& tensor, std::uint64_t offset,
                             std::span<std::byte> out) const {
    if (offset > tensor.size || out.size() > tensor.size - offset) {
        return fail(ErrorCode::InvalidArgument, "read of {} bytes at {} is outside tensor {} ({})",
                    out.size(), offset, tensor.name, tensor.size);
    }
    return file_.read_exact(tensor.offset + offset, out);
}

Result<std::vector<std::byte>> SafetensorsFile::read_all(const TensorInfo& tensor) const {
    std::vector<std::byte> bytes(tensor.size);
    if (auto read = file_.read_exact(tensor.offset, bytes); !read) {
        return forward_error(read);
    }
    return bytes;
}

Result<Checkpoint> Checkpoint::open(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> paths;
    std::filesystem::path index_path = dir / "model.safetensors.index.json";
    std::error_code fs_error;
    if (!std::filesystem::exists(index_path, fs_error)) {
        const auto consolidated = dir / "consolidated.safetensors.index.json";
        if (std::filesystem::exists(consolidated, fs_error)) {
            index_path = consolidated;
        }
    }
    if (std::filesystem::exists(index_path, fs_error)) {
        auto text = read_text_file(index_path);
        if (!text) {
            return forward_error(text);
        }
        const auto index = nlohmann::json::parse(*text, nullptr, false);
        if (index.is_discarded() || !index.contains("weight_map") ||
            !index["weight_map"].is_object()) {
            return fail(ErrorCode::Format, "{}: no weight_map object", index_path.string());
        }
        std::vector<std::string> names;
        for (const auto& [tensor, file_name] : index["weight_map"].items()) {
            if (!file_name.is_string()) {
                return fail(ErrorCode::Format, "{}: weight_map value for {} is not a string",
                            index_path.string(), tensor);
            }
            names.push_back(file_name.get<std::string>());
        }
        std::ranges::sort(names);
        const auto [first, last] = std::ranges::unique(names);
        names.erase(first, last);
        for (const auto& name : names) {
            paths.push_back(dir / name);
        }
    } else {
        for (const auto& item : std::filesystem::directory_iterator(dir, fs_error)) {
            if (item.path().extension() == ".safetensors") {
                paths.push_back(item.path());
            }
        }
        if (fs_error) {
            return fail(ErrorCode::Io, "cannot list {}: {}", dir.string(), fs_error.message());
        }
        std::ranges::sort(paths);
    }
    if (paths.empty()) {
        return fail(ErrorCode::NotFound, "{}: no safetensors files", dir.string());
    }

    Checkpoint checkpoint;
    checkpoint.dir_ = dir;
    for (const auto& path : paths) {
        auto file = SafetensorsFile::open(path);
        if (!file) {
            return forward_error(file);
        }
        checkpoint.files_.push_back(std::make_unique<SafetensorsFile>(std::move(*file)));
        const SafetensorsFile* stored = checkpoint.files_.back().get();
        for (const auto& tensor : stored->tensors()) {
            const auto [it, inserted] =
                checkpoint.index_.emplace(tensor.name, Entry{stored, &tensor});
            if (!inserted) {
                return fail(ErrorCode::Format, "tensor {} is in both {} and {}", tensor.name,
                            it->second.file->path().filename().string(), path.filename().string());
            }
        }
    }
    return checkpoint;
}

std::optional<Checkpoint::Entry> Checkpoint::find(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<Checkpoint::Entry> Checkpoint::entries() const {
    std::vector<Entry> all;
    all.reserve(index_.size());
    for (const auto& [name, entry] : index_) {
        all.push_back(entry);
    }
    return all;
}

TensorSource tensor_from_bytes(std::string name, DType dtype, std::vector<std::int64_t> shape,
                               std::span<const std::byte> bytes) {
    TensorSource source;
    source.name = std::move(name);
    source.dtype = dtype;
    source.shape = std::move(shape);
    source.read = [bytes](std::uint64_t offset, std::span<std::byte> out) -> Status {
        if (offset > bytes.size() || out.size() > bytes.size() - offset) {
            return fail(ErrorCode::InvalidArgument, "read past the end of an in-memory tensor");
        }
        std::ranges::copy(bytes.subspan(offset, out.size()), out.begin());
        return {};
    };
    return source;
}

TensorSource tensor_from_file(std::string name, const SafetensorsFile& file,
                              const TensorInfo& tensor) {
    TensorSource source;
    source.name = std::move(name);
    source.dtype = tensor.dtype;
    source.shape = tensor.shape;
    source.read = [&file, &tensor](std::uint64_t offset, std::span<std::byte> out) {
        return file.read(tensor, offset, out);
    };
    return source;
}

Status write_safetensors(const std::filesystem::path& path, std::span<const TensorSource> tensors,
                         const Metadata& metadata) {
    // ordered_json keeps keys in insertion order, so the header lists the tensors in
    // the same order as the data part. Plain nlohmann::json would sort the keys.
    nlohmann::ordered_json header = nlohmann::ordered_json::object();
    if (!metadata.empty()) {
        header["__metadata__"] = metadata;
    }
    std::vector<std::uint64_t> sizes;
    std::uint64_t offset = 0;
    for (const auto& tensor : tensors) {
        auto bytes = tensor_bytes(tensor.dtype, tensor.shape);
        if (!bytes) {
            return forward_error(bytes, "tensor " + tensor.name);
        }
        if (header.contains(tensor.name)) {
            return fail(ErrorCode::InvalidArgument, "tensor {} appears twice", tensor.name);
        }
        header[tensor.name] = {{"dtype", std::string(dtype_name(tensor.dtype))},
                               {"shape", tensor.shape},
                               {"data_offsets", {offset, offset + *bytes}}};
        sizes.push_back(*bytes);
        offset += *bytes;
    }

    std::string json = header.dump();
    const auto padded = (json.size() + kHeaderAlignment - 1) / kHeaderAlignment * kHeaderAlignment;
    json.resize(padded, ' ');

    auto temp_path = path;
    temp_path += ".tmp";
    auto file = File::create(temp_path);
    if (!file) {
        return forward_error(file);
    }
    const auto length =
        std::bit_cast<std::array<std::byte, 8>>(static_cast<std::uint64_t>(json.size()));
    if (auto written = file->write_exact(0, length); !written) {
        return forward_error(written);
    }
    if (auto written = file->write_exact(8, std::as_bytes(std::span(json))); !written) {
        return forward_error(written);
    }

    std::vector<std::byte> chunk(kCopyChunkBytes);
    std::uint64_t file_offset = 8 + json.size();
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        for (std::uint64_t done = 0; done < sizes[i];) {
            const auto n =
                static_cast<std::size_t>(std::min<std::uint64_t>(chunk.size(), sizes[i] - done));
            const std::span<std::byte> part(chunk.data(), n);
            if (auto read = tensors[i].read(done, part); !read) {
                return forward_error(read, "tensor " + tensors[i].name);
            }
            if (auto written = file->write_exact(file_offset, part); !written) {
                return forward_error(written);
            }
            done += n;
            file_offset += n;
        }
    }
    if (auto synced = file->sync(); !synced) {
        return forward_error(synced);
    }

    std::error_code error;
    std::filesystem::rename(temp_path, path, error);
    if (error) {
        return fail(ErrorCode::Io, "rename {} to {}: {}", temp_path.string(), path.string(),
                    error.message());
    }
    return {};
}

} // namespace macinfer
